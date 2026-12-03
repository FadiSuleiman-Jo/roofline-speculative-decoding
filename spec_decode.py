"""Speculative decoding with MTP draft heads on a frozen base model, batched, with per-row acceptance.

One engine does both plain and speculative decoding: k = 0 drafted tokens IS plain autoregressive
decoding (no heads, no extra work), so the baseline and the speculative decoder share every line of
code that is not about drafting. That keeps the comparison fair.

One step, for every row b of the batch at once:
  input   [x, g_1 .. g_k]   x = the token chosen last step (not yet in the KV cache), g = head drafts
  verify  one forward pass over the k+1 tokens -> the base model's distribution after each of them
  accept  a_b = number of leading drafts the base model agrees with (0..k), decided per row
  emit    g_1 .. g_a and one more token from the base model (the "bonus" or corrected token): a_b + 1 tokens
  next    the heads read the hidden state at the last accepted position and draft the next k tokens

  greedy (temperature 0): g_j is accepted if it equals the base model's argmax; the output is token for
      token the base model's own greedy decoding (tested in float32).
  sampling (temperature T > 0): drafts are sampled from the heads' distribution q_j, accepted with
      probability min(1, p_j(g_j) / q_j(g_j)), and a rejection is replaced by a sample from
      norm(max(0, p_j - q_j)) (Leviathan et al. 2023). Every emitted token is distributed exactly as
      sampling from the base model at temperature T (tested statistically).

KV cache (SlotCache): allocated once for the whole generation, one buffer per layer; each pass writes
its k+1 new entries at each row's own position. Rejected drafts need no clean-up: the row's length only
advances by a_b + 1, so their entries are masked and later overwritten. Nothing is ever copied, unlike
Hugging Face's DynamicCache, which concatenates (copies) the whole cache on every pass.

    import spec_decode as SD
    dec = SD.SpecDecoder(model, heads, vocab, extra_layers)          # heads=None -> plain decoding only
    res = dec.generate(prompts, max_new_tokens=128, k=3)             # greedy
    res = dec.generate(prompts, 128, k=3, temperature=1.0, seed=0)   # sampling
    res.tokens (B, N) | res.accepted (steps, B) | res.tokens_per_pass (B,) | res.step_ms, res.ttft_ms
"""
from contextlib import nullcontext
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch.profiler import record_function

import fast_attention as FA

# Set True to name the parts of every pass for the PyTorch profiler (prefill, draft, verify, logits, accept,
# bookkeeping, sync); hpc_bench.py does this for the time breakdown. Off by default: no overhead.
LABELS = False


def _lab(name):
    return record_function(name) if LABELS else nullcontext()


# ------------------------------------------------------------------ KV cache
class SlotCache:
    """Preallocated KV cache. Implements the one method Hugging Face's attention calls,
    update(key, value, layer_idx), which stores the new entries and returns the keys / values to attend to."""

    def __init__(self, n_layers, batch, kv_heads, head_dim, max_len, dtype, device):
        # zeros, not empty: attention reads masked columns too, and masks them by adding -inf to the score.
        # Reused GPU memory can hold NaN / inf bit patterns, and NaN + (-inf) = NaN poisons the whole row.
        # Masked columns must therefore always hold finite values (zeros, or rejected drafts' keys / values).
        self.k = [torch.zeros(batch, kv_heads, max_len, head_dim, dtype=dtype, device=device) for _ in range(n_layers)]
        self.v = [torch.zeros_like(t) for t in self.k]
        self.max_len = max_len
        self.bidx = torch.arange(batch, device=device)[:, None]
        self.start = 0      # all rows write at the same column `start` (fast path) ...
        self.cols = None    # ... or row b writes at columns cols[b] (B, q)
        self.view = 0       # columns returned to attention

    def set_uniform(self, start, view):
        self.start, self.cols, self.view = start, None, view

    def set_rows(self, cols, view):
        self.cols, self.view = cols, view

    def update(self, key, value, layer_idx, *args, **kwargs):
        K, V = self.k[layer_idx], self.v[layer_idx]
        if self.cols is None:
            q = key.shape[2]
            K[:, :, self.start:self.start + q] = key
            V[:, :, self.start:self.start + q] = value
        else:  # advanced indexing puts (B, q) first: values (B, q, kv_heads, head_dim)
            K[self.bidx, :, self.cols] = key.transpose(1, 2)
            V[self.bidx, :, self.cols] = value.transpose(1, 2)
        return K[:, :, :self.view], V[:, :, :self.view]

    def get_seq_length(self, layer_idx=0):
        return self.view

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in self.k + self.v)


# ---------------------------------------------------------------- acceptance
def accept_greedy(logits, drafts, enabled):
    """logits (B, q, V); drafts (B, k) or None; enabled (B, k) bool or None (per-row draft length).
    Returns accepted count a (B,), emitted tokens (B, q) of which the first a+1 are valid, next token (B,)."""
    target = logits.argmax(-1)
    B = target.shape[0]
    if drafts is None:
        return torch.zeros(B, dtype=torch.long, device=target.device), target, target[:, 0]
    k = drafts.shape[1]
    match = drafts == target[:, :k]
    if enabled is not None:
        match &= enabled
    a = match.long().cumprod(1).sum(1)
    # accepted drafts equal the base model's argmax, so the emitted tokens are simply target[:, :a+1]
    return a, target, target.gather(1, a[:, None]).squeeze(1)


def accept_sample(logits, drafts, q_sub, draft_sub, sub_ids, enabled, temperature, gen, residual=True):
    """Speculative sampling. logits (B, q, V) of the base model; drafts (B, k) full-vocabulary ids sampled from
    q_sub (B, k, V') over the head vocabulary sub_ids (V',) (None = full vocabulary); draft_sub (B, k) their
    head-vocabulary indices. Returns a (B,), emitted (B, q), next token (B,).
    residual=False samples a rejected position from p instead of norm(max(0, p - q)): a common mistake that
    biases the output; it exists only so the tests can show they detect it."""
    lg = logits.float() / temperature
    lse = torch.logsumexp(lg, -1)                                               # (B, q)
    B, q, V = lg.shape
    bidx = torch.arange(B, device=lg.device)
    if drafts is None:
        nxt = torch.multinomial((lg[:, 0] - lse[:, :1]).exp(), 1, generator=gen).squeeze(1)
        return torch.zeros(B, dtype=torch.long, device=lg.device), nxt[:, None], nxt
    k = drafts.shape[1]
    p_g = (lg[:, :k].gather(-1, drafts[..., None]).squeeze(-1) - lse[:, :k]).exp()  # p_j(g_j)
    q_g = q_sub.gather(-1, draft_sub[..., None]).squeeze(-1)                      # q_j(g_j) > 0
    u = torch.rand(B, k, device=lg.device, generator=gen)
    acc = u * q_g < p_g                                                         # u < p/q, i.e. min(1, p/q)
    if enabled is not None:
        acc &= enabled
    a = acc.long().cumprod(1).sum(1)
    # next token: from norm(max(0, p_a - q_a)) after a rejection at draft a, or from p_k if all k were accepted
    P = (lg[bidx, a] - lse[bidx, a, None]).exp()                                 # (B, V)
    ai = a.clamp(max=k - 1)
    rejected = a < k
    if enabled is not None:
        rejected &= enabled[bidx, ai]  # a row that ran out of drafts samples from p directly
    qa = q_sub[bidx, ai] * (rejected & residual)[:, None]                       # (B, V'), 0 when no rejection
    R = P.clone()
    if sub_ids is None:
        R = (P - qa).clamp_min(0)
    else:
        R[:, sub_ids] = (P[:, sub_ids] - qa).clamp_min(0)
    s = R.sum(-1, keepdim=True)
    R = torch.where(s > 0, R / s.clamp_min(1e-30), P)
    nxt = torch.multinomial(R, 1, generator=gen).squeeze(1)
    emitted = torch.cat([drafts, drafts.new_zeros(B, 1)], 1)
    emitted[bidx, a] = nxt
    return a, emitted, nxt


# -------------------------------------------------------------------- engine
@dataclass
class Result:
    tokens: torch.Tensor            # (B, N) generated tokens (CPU); row b is valid up to lengths[b]
    lengths: list                   # tokens generated per row
    accepted: torch.Tensor          # (steps, B) drafts accepted per pass; -1 once a row is finished (CPU)
    k_used: list                    # draft length of every pass (list of int, or per-row lists)
    steps: int                      # verification passes after the prompt pass
    ttft_ms: float = float("nan")   # prompt pass + first token
    step_ms: list = field(default_factory=list)
    total_ms: float = float("nan")
    cache_gib: float = float("nan")

    @property
    def tokens_per_pass(self):
        """Per row: tokens emitted per verification pass while the row was running (1 = plain decoding)."""
        live = self.accepted >= 0
        return ((self.accepted.clamp_min(0) + 1) * live).sum(0) / live.sum(0).clamp_min(1)

    def tokens_per_s(self):
        return sum(self.lengths) / (self.total_ms / 1000) if self.total_ms == self.total_ms else float("nan")


class SpecDecoder:
    def __init__(self, model, heads=None, vocab=None, extra_layers=(), attn="sdpa_fold", fused=True):
        """fused: run all k heads as one matrix multiply for their residual blocks and one for their output layer,
        instead of 4 small operations per head (heads with one residual block each, as trained here)."""
        self.model = model
        self.dec = model.get_decoder()
        self.lm = model.get_output_embeddings()
        self.heads, self.vocab = heads, vocab
        self.fused = bool(fused and heads is not None and heads.config.get("head_layers", 1) == 1)
        if self.fused:
            self._W = torch.cat([h[0].linear.weight for h in heads.heads], 0).detach()  # (K*d, d)
            self._b = torch.cat([h[0].linear.bias for h in heads.heads], 0).detach()
        self.extra_layers = list(extra_layers) if heads is not None and heads.fusion is not None else []
        if attn:
            FA.use(model, attn)
        cfg = model.config
        self.n_layers = cfg.num_hidden_layers
        self.kv_heads = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
        self.head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        self.layer_types = set(getattr(cfg, "layer_types", None) or ["full_attention"])
        self.pad_id = getattr(cfg, "pad_token_id", None)
        self._captured = {}
        self._hooks = []
        self._drafting = False

    # -- hooks: outputs of the decoder layers the multi-layer heads read
    def _hook(self, i):
        def f(_m, _inp, out):
            self._captured[i] = out[0] if isinstance(out, (tuple, list)) else out
        return f

    def _attach(self):
        self._hooks = [self.dec.layers[i].register_forward_hook(self._hook(i)) for i in self.extra_layers]

    def _detach(self):
        for h in self._hooks:
            h.remove()
        self._hooks, self._captured = [], {}

    def _forward(self, ids, mask4d, pos):
        masks = {t: mask4d for t in self.layer_types}  # a ready mask: Hugging Face builds none
        out = self.dec(input_ids=ids, attention_mask=masks, position_ids=pos, past_key_values=self.cache,
                       use_cache=True)
        return out.last_hidden_state

    # -- drafting
    def head_logits(self, h, extras, k):
        """Logits of heads 1..k over the head vocabulary, (B, k, V'), from final hidden states h (B, d)."""
        if not self.fused:
            outs = self.heads(h, extras, k=k)
            return torch.stack([self.vocab.logits(o) for o in outs], dim=1)
        if self.heads.fusion is not None:
            h = self.heads.fusion(h, extras)
        d = h.shape[-1]
        z = F.linear(h, self._W[:k * d], self._b[:k * d]).view(h.shape[0], k, d)  # every head's linear at once
        return self.vocab.logits(h[:, None, :] + F.silu(z))                         # every head's output layer at once

    def _propose(self, k, temperature, gen):
        extras = [self._extras_last[i] for i in self.extra_layers] or None
        logits = self.head_logits(self._h_last, extras, k)                      # (B, k, V')
        if temperature == 0:
            sub = logits.argmax(-1)
            return self.vocab.to_full(sub), None, sub
        q = (logits.float() / temperature).softmax(-1)
        sub = torch.multinomial(q.flatten(0, 1), 1, generator=gen).view(q.shape[:2])
        return self.vocab.to_full(sub), q, sub

    def _keep_last(self, hidden, idx):
        """Hidden state (and layer outputs) at index idx (B,) of this pass: what the heads read next."""
        if not self._drafting:
            return
        b = torch.arange(hidden.shape[0], device=hidden.device)
        self._h_last = hidden[b, idx]
        self._extras_last = {i: self._captured[i][b, idx] for i in self.extra_layers}

    @torch.no_grad()
    def generate(self, prompts, max_new_tokens, k=0, temperature=0.0, seed=0, clock=None, stop_at_eos=False,
                 eos_id=None, controller=None):
        """prompts: list of token-id lists. max_new_tokens: an int, or one value per row (e.g. each prompt's clean
        answer length); every row generates exactly that many tokens unless stop_at_eos. k: drafted tokens per pass,
        an int for the whole batch or one value per row (each row accepts at most its own k). controller (step 4,
        controller.py): an object with max_k, reset(batch, lengths), choose(step, batch) -> k before every pass and
        observe(k, hist) after it, hist[a] = running rows that accepted a drafts; overrides k. hist travels in
        the pass's one existing GPU->CPU synchronisation.
        clock: bench_baseline.Clock for CUDA-event timing."""
        device = self.lm.weight.device
        B = len(prompts)
        n_row = [max_new_tokens] * B if isinstance(max_new_tokens, int) else [int(n) for n in max_new_tokens]
        if len(n_row) != B or min(n_row) < 1:
            raise ValueError("max_new_tokens: one value >= 1 per prompt")
        N = max(n_row)
        k_row = None
        if not isinstance(k, int):
            k_row = torch.as_tensor(list(k), dtype=torch.long, device=device)
            kmax = int(k_row.max())
        else:
            kmax = k
        if controller is not None:
            kmax = controller.max_k
        if kmax > 0 and self.heads is None:
            raise ValueError("k > 0 needs draft heads")
        if self.heads is not None and kmax > self.heads.num_heads:
            raise ValueError(f"k={kmax} but only {self.heads.num_heads} heads")
        gen = torch.Generator(device=device).manual_seed(seed) if temperature > 0 else None
        eos_id = eos_id if eos_id is not None else getattr(self.model.config, "eos_token_id", None)
        stop_eos = stop_at_eos and eos_id is not None

        # ---- prompt pass: left-pad so every prompt ends in the same column P
        P = max(len(p) for p in prompts)
        pads = [P - len(p) for p in prompts]
        pad_id = self.pad_id if self.pad_id is not None else 0
        ids = torch.full((B, P), pad_id, dtype=torch.long)
        for b, p in enumerate(prompts):
            ids[b, pads[b]:] = torch.as_tensor(p)
        ids = ids.to(device)
        pad = torch.as_tensor(pads, device=device)
        n_lim = torch.as_tensor(n_row, device=device)
        no_pad = max(pads) == 0
        max_len = P + N + 2 * (kmax + 1)
        self.cache = SlotCache(self.n_layers, B, self.kv_heads, self.head_dim, max_len, self.lm.weight.dtype, device)
        ar = torch.arange(max_len, device=device)
        bidx = torch.arange(B, device=device)
        self._drafting = kmax > 0
        if self._drafting:
            self._attach()
        marks = [clock.mark()] if clock else []
        try:
            col = ar[:P]
            if no_pad:
                mask = None  # one unpadded prompt per row: causal attention needs no mask (flash kernel)
            else:
                mask = (col[None, :, None] >= col[None, None, :]) & (col[None, None, :] >= pad[:, None, None])
                mask |= ~mask.any(-1, keepdim=True)  # padding rows see nothing: let them see all (unused, avoids NaN)
                mask = mask[:, None]
            pos = (col[None, :] - pad[:, None]).clamp_min(0)
            self.cache.set_uniform(0, P)
            with _lab("prefill"):
                hidden = self._forward(ids, mask, pos)
                logits = self.lm(hidden[:, -1:])
            if temperature == 0:
                nxt = logits[:, 0].argmax(-1)
            else:
                lg = logits[:, 0].float() / temperature
                nxt = torch.multinomial(lg.softmax(-1), 1, generator=gen).squeeze(1)
            self._keep_last(hidden, torch.full((B,), P - 1, device=device))
            out = torch.zeros(B, N + 2 * (kmax + 1), dtype=torch.long, device=device)
            out[:, 0] = nxt
            out_len = torch.ones(B, dtype=torch.long, device=device)
            length = torch.full((B,), P, dtype=torch.long, device=device)   # cache columns in use, per row
            done = out_len >= n_lim
            if stop_eos:
                done |= nxt == eos_id
            self._out, self._out_len = out, out_len  # read by tests that supply their own drafts
            if controller is not None:
                controller.reset(B, n_row)
            if clock:
                marks.append(clock.mark())
            accepted, k_used = [], []
            len_max, uniform, steps = P, True, 0
            n_done_cpu = B if N == 1 else 0
            while n_done_cpu < B and steps < N:
                kk = controller.choose(steps, B) if controller is not None else (k if k_row is None else k_row)
                if isinstance(kk, int):
                    kq, enabled = kk, None
                else:
                    kk = torch.as_tensor(kk, device=device)
                    kq = int(kk.max())
                    enabled = ar[:kq][None, :] < kk[:, None] if kq > 0 else None
                q = kq + 1
                if kq > 0:
                    with _lab("draft"):
                        drafts, q_sub, draft_sub = self._propose(kq, temperature, gen)
                        feed = drafts if enabled is None else drafts.masked_fill(~enabled, pad_id)
                        inp = torch.cat([nxt[:, None], feed], 1)
                else:
                    drafts = q_sub = draft_sub = None
                    inp = nxt[:, None]
                # plain steps while every row is at the same length: rows that finished keep stepping along
                # (their extra tokens are dropped), so lengths stay known on the CPU and nothing is synchronised
                lockstep = kq == 0 and uniform and not stop_eos
                view = len_max + q
                cols = length[:, None] + ar[:q]
                if uniform:
                    self.cache.set_uniform(len_max, view)
                else:
                    self.cache.set_rows(cols, view)
                if q == 1 and uniform and no_pad:
                    mask = None  # every row sees exactly columns 0..view-1: no mask needed
                else:
                    c = ar[:view]
                    mask = ((c[None, None, :] <= cols[:, :, None]) & (c[None, None, :] >= pad[:, None, None]))[:, None]
                with _lab("verify"):
                    hidden = self._forward(inp, mask, cols - pad[:, None])
                with _lab("logits"):
                    logits = self.lm(hidden)
                with _lab("accept"):
                    if temperature == 0:
                        a, emitted, nxt = accept_greedy(logits, drafts, enabled)
                    else:
                        sub_ids = self.vocab.ids if self.vocab is not None else None
                        a, emitted, nxt = accept_sample(logits, drafts, q_sub, draft_sub, sub_ids, enabled, temperature,
                                                        gen)
                    self._keep_last(hidden, a)
                with _lab("bookkeeping"):
                    if controller is not None and not lockstep:  # accepted drafts of the rows still running
                        hist = torch.bincount(torch.where(done, kq + 1, a), minlength=kq + 2)[:kq + 1]
                    accepted.append(torch.where(done, -1, a))
                    adv = a + 1 if lockstep else (a + 1) * ~done  # finished rows stop moving (keeps the cache bounded)
                    out[bidx[:, None], out_len[:, None] + ar[:q]] = emitted
                    if stop_eos:
                        done |= ((emitted == eos_id) & (ar[:q][None, :] <= a[:, None])).any(1)
                    out_len += adv
                    length += adv
                    done |= out_len >= n_lim
                    steps += 1
                    k_used.append(kk)
                if lockstep:
                    # every row advanced by exactly one and all rows have the same length: known without the GPU
                    len_max += 1
                    n_done_cpu = B if len_max - P + 1 >= N else 0
                    if controller is not None:
                        controller.observe(0, None)
                else:
                    uniform = B == 1  # a single row is always "uniform": it keeps the cheap slice writes
                    with _lab("sync"):
                        st = torch.stack([length.max(), done.sum()])
                        if controller is not None:
                            st = torch.cat([st, hist])
                        stats = st.tolist()  # the one GPU->CPU sync per pass
                    len_max, n_done_cpu = int(stats[0]), int(stats[1])
                    if controller is not None:
                        controller.observe(kq, [int(x) for x in stats[2:]])
                if clock:
                    marks.append(clock.mark())
        finally:
            self._detach()
            self._out = self._out_len = None
        if clock:
            clock.sync()
        k_used = [x if isinstance(x, int) else x.tolist() for x in k_used]
        res = Result(tokens=out[:, :N].cpu(), lengths=n_row, accepted=torch.stack(accepted).cpu() if accepted else
                     torch.zeros(0, B, dtype=torch.long), k_used=k_used, steps=steps,
                     cache_gib=self.cache.nbytes() / 2**30)
        if clock:
            res.ttft_ms = clock.ms(marks[0], marks[1])
            res.step_ms = [clock.ms(marks[i], marks[i + 1]) for i in range(1, len(marks) - 1)]
            res.total_ms = clock.ms(marks[0], marks[-1])
        self.cache = None
        return res


def load_decoder(model, heads_path=None, attn="sdpa_fold", dtype=None, fused=True):
    """SpecDecoder with heads from an exported <variant>/<tag>.pt file (or no heads: plain decoding)."""
    if heads_path is None:
        return SpecDecoder(model, attn=attn)
    import heads as H

    heads, vocab, payload = H.load_heads(heads_path, model, dtype=dtype)
    return SpecDecoder(model, heads, vocab, payload["extra_layers"], attn=attn, fused=fused)
