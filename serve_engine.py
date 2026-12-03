"""Step 5: continuous batching for the speculative decoder (one GPU process), and the static-batching baseline.

Static batching (steps 2-4, and Hugging Face's generate) runs a batch until its longest answer is done: rows that
finished early keep being computed (step 4: 31-44% of the GPU's work at batch 4-64), and a new request waits for the
whole batch. Continuous batching admits and retires requests at every step:

  pool      one preallocated KV cache of `slots` rows x max_len columns (PoolCache). The active requests always
            occupy rows 0..n-1, so a decoding step runs on exactly the n active rows (a contiguous slice: no copy)
  admit     waiting requests are prefilled into free rows. Requests of similar prompt length (same length bucket)
            are prefilled together in one pass, so the batch is efficient and padding stays small; the oldest
            waiting request always goes first, so nobody starves (prefill="bucket"; "single" = one request per
            pass, "fifo" = oldest requests together whatever their length)
  step      one speculative step for all n active rows: the controller picks k for the current n before the step
            (k = 0 is plain decoding); each row accepts its own number of drafts
  retire    finished rows leave at once. The pool is compacted: the last active rows move into the holes (their KV
            entries, columns 0..length), so the active rows stay contiguous

A speculative step synchronises with the GPU once (to learn the accepted counts), as in step 4. A plain step
(k = 0) does not: every row gains exactly one token, so the CPU knows the lengths and the finished rows and keeps
queuing work while the GPU runs (elide_sync, step 5b). Tokens are read back only when a request finishes.

    eng = Engine(dec, slots=32, max_len=1700, policy=controller.make("adaptive", cost, config))
    eng.add(Request(rid=0, prompt=[...], n_new=64)); finished = eng.step()   # call step() until idle
"""
import bisect
import collections
import time
from dataclasses import dataclass, field

import torch

import spec_decode as SD

BUCKETS = (64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 8192)


def bucket(n):
    return bisect.bisect_left(BUCKETS, n)


@dataclass
class Request:
    rid: object
    prompt: list
    n_new: int
    run_id: str = ""
    client: int = 0
    user: int = 0
    group: str = ""
    t_send: float = float("nan")    # client clock (time.monotonic: system-wide on Linux, comparable across processes)
    t_arrive: float = float("nan")  # the server received it
    t_admit: float = float("nan")   # its prefill started
    t_first: float = float("nan")   # first token ready (prefill done)
    t_done: float = float("nan")    # last token ready
    passes: int = 0                 # decoding steps it took part in
    accepted: int = 0               # drafts accepted
    drafted: int = 0                # drafts proposed
    tokens: list = field(default_factory=list)

    def result(self):
        return dict(rid=self.rid, client=self.client, user=self.user, group=self.group, prompt_len=len(self.prompt),
                    n_new=self.n_new, t_send=self.t_send, t_arrive=self.t_arrive, t_admit=self.t_admit,
                    t_first=self.t_first, t_done=self.t_done, passes=self.passes, accepted=self.accepted,
                    drafted=self.drafted)


class PoolCache(SD.SlotCache):
    """SlotCache whose passes work on a range of rows r0..r1-1 of a larger pool."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.slots = self.k[0].shape[0]
        self._ar = torch.arange(self.slots, device=self.k[0].device)
        self.rows(0, self.slots)

    def rows(self, r0, r1):
        self.r0, self.r1 = r0, r1
        self.bidx = self._ar[:r1 - r0, None]

    def update(self, key, value, layer_idx, *args, **kwargs):
        K, V = self.k[layer_idx][self.r0:self.r1], self.v[layer_idx][self.r0:self.r1]  # views: writes go to the pool
        if self.cols is None:
            q = key.shape[2]
            K[:, :, self.start:self.start + q] = key
            V[:, :, self.start:self.start + q] = value
        else:
            K[self.bidx, :, self.cols] = key.transpose(1, 2)
            V[self.bidx, :, self.cols] = value.transpose(1, 2)
        return K[:, :, :self.view], V[:, :, :self.view]


class Engine:
    """Continuous batching. policy: a controller.py object (choose(step, n, ctx) -> k, observe(k, hist), max_k)."""

    def __init__(self, dec, slots, max_len, policy, prefill="bucket", prefill_tokens=4096, log_steps=True,
                 elide_sync=True):
        self.dec, self.policy, self.prefill_mode, self.prefill_tokens = dec, policy, prefill, int(prefill_tokens)
        # plain steps (k = 0) need no GPU->CPU synchronisation: every row gains exactly one token, so the CPU knows
        # the new lengths and which rows finish (step 5b; False = step 5: synchronise after every step)
        self.elide_sync = bool(elide_sync)
        self.device = dec.lm.weight.device
        self.cuda = self.device.type == "cuda"
        dtype = dec.lm.weight.dtype
        self.kmax = int(policy.max_k)
        if self.kmax > 0 and dec.heads is None:
            raise ValueError("this policy drafts, but the decoder has no heads")
        self.S, self.max_len = int(slots), int(max_len)
        self.pool = PoolCache(dec.n_layers, self.S, dec.kv_heads, dec.head_dim, self.max_len, dtype, self.device)
        S, dev = self.S, self.device
        self.length = torch.zeros(S, dtype=torch.long, device=dev)   # KV columns in use (left padding included)
        self.pad = torch.zeros(S, dtype=torch.long, device=dev)      # left-padding columns of the row's prompt
        self.nxt = torch.zeros(S, dtype=torch.long, device=dev)      # next input token (not yet in the cache)
        self.out_len = torch.zeros(S, dtype=torch.long, device=dev)
        self.n_lim = torch.ones(S, dtype=torch.long, device=dev)
        self.out_w = 0
        self.out = None                                              # (S, out_w) generated tokens, sized on demand
        self.len_cpu, self.pad_cpu = [0] * S, [0] * S                 # CPU copies (known after each synchronisation)
        self.outlen_cpu = [0] * S
        self.ar = torch.arange(self.max_len + 2 * (self.kmax + 1), device=dev)
        self.drafting = self.kmax > 0
        d = dec.lm.weight.shape[1]
        self.h_last = torch.zeros(S, d, dtype=dtype, device=dev) if self.drafting else None
        self.extras = {i: torch.zeros(S, d, dtype=dtype, device=dev) for i in dec.extra_layers} if self.drafting else {}
        dec._drafting = self.drafting
        if self.drafting:
            dec._attach()
        dec.cache = self.pool
        if hasattr(policy, "reset"):
            policy.reset(1, [])
        if hasattr(policy, "diverged"):
            policy.diverged = True  # rows always differ in length here: plain steps use the per-row path
        self.waiting = collections.deque()
        self.active = []            # Request in row i
        self.steps = 0
        self.log_steps = log_steps
        self.step_log = []
        self.stats = collections.Counter()

    # ------------------------------------------------------------------ queue
    def add(self, req, t=None):
        if len(req.prompt) + req.n_new + 2 * (self.kmax + 1) > self.max_len:
            raise ValueError(f"request {req.rid}: prompt {len(req.prompt)} + {req.n_new} new tokens exceed max_len "
                             f"{self.max_len}")
        req.t_arrive = time.monotonic() if t is None else t
        self.waiting.append(req)

    def has_work(self):
        return bool(self.waiting or self.active)

    def n_active(self):
        return len(self.active)

    def _sync(self):
        if self.cuda:
            torch.cuda.synchronize(self.device)

    # ------------------------------------------------------------------ one engine iteration
    @torch.no_grad()
    def step(self):
        """At most one prefill pass (if requests wait and rows are free), then one decoding step for all active
        rows. Returns the requests that finished."""
        finished = []
        if self.waiting and len(self.active) < self.S:
            finished += self._prefill()
        if self.active:
            finished += self._decode()
        return finished

    def _take(self):
        """Requests for the next prefill pass: the oldest waiting request, plus (bucket / fifo) more waiting
        requests while rows are free and the padded pass stays within prefill_tokens."""
        free = self.S - len(self.active)
        first = self.waiting[0]
        take, P = [0], len(first.prompt)
        if self.prefill_mode != "single":
            b0 = bucket(len(first.prompt))
            for i in range(1, len(self.waiting)):
                if len(take) >= free:
                    break
                L = len(self.waiting[i].prompt)
                if self.prefill_mode == "bucket" and bucket(L) != b0:
                    continue
                if (len(take) + 1) * max(P, L) > self.prefill_tokens:
                    if self.prefill_mode == "fifo":
                        break
                    continue
                take.append(i)
                P = max(P, L)
        reqs = [self.waiting[i] for i in take]
        keep = set(take)
        self.waiting = collections.deque(r for i, r in enumerate(self.waiting) if i not in keep)
        return reqs

    def _prefill(self):
        t0 = time.perf_counter()
        dec, dev = self.dec, self.device
        reqs = self._take()
        m, n = len(reqs), len(self.active)
        P = max(len(r.prompt) for r in reqs)
        pads = [P - len(r.prompt) for r in reqs]
        t_admit = time.monotonic()
        pad_id = dec.pad_id if dec.pad_id is not None else 0
        ids = torch.full((m, P), pad_id, dtype=torch.long)
        for b, r in enumerate(reqs):
            ids[b, pads[b]:] = torch.as_tensor(r.prompt)
            r.t_admit = t_admit
        ids = ids.to(dev)
        pad = torch.as_tensor(pads, device=dev)
        col = self.ar[:P]
        if max(pads) == 0:
            mask = None  # same-length prompts: causal attention without a mask
        else:
            mask = (col[None, :, None] >= col[None, None, :]) & (col[None, None, :] >= pad[:, None, None])
            mask |= ~mask.any(-1, keepdim=True)
            mask = mask[:, None]
        pos = (col[None, :] - pad[:, None]).clamp_min(0)
        dec.cache = self.pool
        self.pool.rows(n, n + m)
        self.pool.set_uniform(0, P)
        hidden = dec._forward(ids, mask, pos)
        nxt = dec.lm(hidden[:, -1:])[:, 0].argmax(-1)
        if self.drafting:
            dec._keep_last(hidden, torch.full((m,), P - 1, device=dev))
            self.h_last[n:n + m] = dec._h_last
            for i in dec.extra_layers:
                self.extras[i][n:n + m] = dec._extras_last[i]
        need = max(r.n_new for r in reqs) + 2 * (self.kmax + 1)
        if self.out is None or need > self.out_w:
            grown = torch.zeros(self.S, need, dtype=torch.long, device=dev)
            if self.out is not None:
                grown[:, :self.out_w] = self.out
            self.out, self.out_w = grown, need
        self.length[n:n + m] = P
        self.pad[n:n + m] = pad
        self.nxt[n:n + m] = nxt
        self.out[n:n + m, 0] = nxt
        self.out_len[n:n + m] = 1
        self.n_lim[n:n + m] = torch.as_tensor([r.n_new for r in reqs], device=dev)
        self._sync()
        self.stats["syncs"] += 1
        t_first = time.monotonic()
        for b, r in enumerate(reqs):
            r.t_first = t_first
            self.len_cpu[n + b], self.pad_cpu[n + b] = P, pads[b]
            self.outlen_cpu[n + b] = 1
        self.active.extend(reqs)
        ms = (time.perf_counter() - t0) * 1000
        self.stats["prefill_passes"] += 1
        self.stats["prefill_requests"] += m
        self.stats["prefill_tokens"] += sum(len(r.prompt) for r in reqs)
        self.stats["prefill_positions"] += m * P
        self.stats["prefill_ms"] += ms
        if self.log_steps:
            self.step_log.append(dict(t=t_first, kind="prefill", n=n + m, waiting=len(self.waiting), k="", m=m, P=P,
                                      pad=sum(pads), ms=round(ms, 3)))
        done = [n + b for b, r in enumerate(reqs) if r.n_new <= 1]
        return self._retire(done, set(done)) if done else []

    def _decode(self):
        t0 = time.perf_counter()
        dec, n = self.dec, len(self.active)
        t_c = time.perf_counter()
        # the context this pass's attention will read: up to the longest active row (left padding included);
        # adaptive_ctx prices the pass at it (step 7), the other policies ignore it
        k = int(self.policy.choose(self.steps, n, ctx=max(self.len_cpu[:n])))
        kq = min(k, self.kmax)
        t_choose = time.perf_counter() - t_c
        q = kq + 1
        nxt = self.nxt[:n]
        if kq > 0:
            dec._h_last = self.h_last[:n]
            dec._extras_last = {i: self.extras[i][:n] for i in dec.extra_layers}
            drafts, _, _ = dec._propose(kq, 0.0, None)
            inp = torch.cat([nxt[:, None], drafts], 1)
        else:
            drafts, inp = None, nxt[:, None]
        lens = self.len_cpu[:n]
        view = max(lens) + q
        length, pad = self.length[:n], self.pad[:n]
        cols = length[:, None] + self.ar[:q]
        dec.cache = self.pool
        self.pool.rows(0, n)
        if n == 1:  # a single row: plain slice writes; no mask at all for a plain step of an unpadded prompt
            self.pool.set_uniform(lens[0], view)
            single = q == 1 and self.pad_cpu[0] == 0
        else:
            self.pool.set_rows(cols, view)
            single = False
        if single:
            mask = None
        else:
            c = self.ar[:view]
            mask = ((c[None, None, :] <= cols[:, :, None]) & (c[None, None, :] >= pad[:, None, None]))[:, None]
        hidden = dec._forward(inp, mask, cols - pad[:, None])
        logits = dec.lm(hidden)
        a, emitted, nxt_new = SD.accept_greedy(logits, drafts, None)
        if self.drafting:
            dec._keep_last(hidden, a)
            self.h_last[:n] = dec._h_last
            for i in dec.extra_layers:
                self.extras[i][:n] = dec._extras_last[i]
        out_len = self.out_len[:n]
        self.out[self.pool.bidx, out_len[:, None] + self.ar[:q]] = emitted
        out_len += a + 1
        length += a + 1
        self.nxt[:n] = nxt_new
        if kq == 0 and self.elide_sync:
            acc = [0] * n  # a plain step: no need to ask the GPU, which keeps running ahead of the CPU
        else:
            acc = a.tolist()  # the one GPU->CPU synchronisation of a speculative step
            self.stats["syncs"] += 1
        t_sync = time.monotonic()
        for r in range(n):
            self.len_cpu[r] += acc[r] + 1
            self.outlen_cpu[r] += acc[r] + 1
        fin = [self.outlen_cpu[r] >= self.active[r].n_new for r in range(n)]
        for r in range(n):
            req = self.active[r]
            req.passes += 1
            req.accepted += acc[r]
            req.drafted += kq
        t_o = time.perf_counter()
        if kq > 0:
            hist = [0] * (kq + 1)
            for x in acc:
                hist[x] += 1
            self.policy.observe(kq, hist)
        else:
            self.policy.observe(0, None)
        t_observe = time.perf_counter() - t_o
        self.steps += 1
        emitted_n = sum(acc) + n
        sum_len = sum(lens) - sum(self.pad_cpu[:n])  # columns each row really attends to (left padding excluded)
        self.stats["steps"] += 1
        self.stats["row_steps"] += n
        self.stats["positions"] += n * q
        self.stats["emitted"] += emitted_n
        self.stats["accepted"] += sum(acc)
        self.stats["drafted"] += n * kq
        self.stats["attn_used"] += sum_len
        self.stats["attn_computed"] += n * (view - q)
        self.stats["controller_ms"] += (t_choose + t_observe) * 1000
        done_rows = [r for r in range(n) if fin[r]]
        ms = (time.perf_counter() - t0) * 1000
        self.stats["decode_ms"] += ms
        if self.log_steps:
            self.step_log.append(dict(t=t_sync, kind="decode", n=n, waiting=len(self.waiting), k=kq, m="", P="",
                                      emitted=emitted_n, view=view, ms=round(ms, 3)))
        return self._retire(done_rows, set(done_rows)) if done_rows else []

    def _retire(self, rows, rows_set):
        """Finished rows leave; the last active rows move into their places (KV columns 0..length, per-row state)."""
        t0 = time.perf_counter()
        n = len(self.active)
        t_done = time.monotonic()
        idx = torch.as_tensor(rows, device=self.device)
        toks = self.out[idx].cpu().tolist()  # synchronises: the finished rows' tokens
        self.stats["syncs"] += 1
        finished = []
        for r, tk in zip(rows, toks):
            req = self.active[r]
            req.tokens = tk[:req.n_new]
            req.t_done = t_done
            finished.append(req)
        new_n = n - len(rows)
        holes = [r for r in rows if r < new_n]
        movers = [r for r in range(new_n, n) if r not in rows_set]
        if holes:
            dst = torch.as_tensor(holes, device=self.device)
            src = torch.as_tensor(movers, device=self.device)
            L = max(self.len_cpu[r] for r in movers)
            for K in self.pool.k + self.pool.v:
                K[dst, :, :L] = K[src, :, :L]
            for t in (self.length, self.pad, self.nxt, self.out_len, self.n_lim, self.out):
                t[dst] = t[src]
            if self.drafting:
                self.h_last[dst] = self.h_last[src]
                for e in self.extras.values():
                    e[dst] = e[src]
            for h, s in zip(holes, movers):
                self.active[h] = self.active[s]
                self.len_cpu[h], self.pad_cpu[h] = self.len_cpu[s], self.pad_cpu[s]
                self.outlen_cpu[h] = self.outlen_cpu[s]
            self.stats["moved_rows"] += len(holes)
            self.stats["moved_bytes"] += 2 * len(self.pool.k) * len(holes) * L * self.pool.k[0].shape[1] * \
                self.pool.k[0].shape[3] * self.pool.k[0].element_size()
        del self.active[new_n:]
        self.stats["retire_ms"] += (time.perf_counter() - t0) * 1000
        self.stats["finished"] += len(finished)
        return finished

    def close(self):
        self.dec._detach()
        self.dec._drafting = False
        self.dec.cache = None
        self.pool = self.out = self.h_last = None
        self.extras = {}


class StaticServer:
    """The baseline scheduler: wait until max_batch requests are queued (or the oldest has waited wait_ms), run
    them as one static batch to completion (SpecDecoder.generate, as in step 4), return them all together."""

    def __init__(self, dec, policy_factory, max_batch, wait_ms=20.0, clock=None):
        self.dec, self.factory, self.max_batch, self.wait_s = dec, policy_factory, int(max_batch), wait_ms / 1000
        self.waiting = collections.deque()
        self.clock = clock
        self.stats = collections.Counter()
        self.step_log = []

    def add(self, req, t=None):
        req.t_arrive = time.monotonic() if t is None else t
        self.waiting.append(req)

    def has_work(self):
        return bool(self.waiting)

    def n_active(self):
        return 0

    @torch.no_grad()
    def step(self):
        if not self.waiting:
            return []
        if len(self.waiting) < self.max_batch and time.monotonic() - self.waiting[0].t_arrive < self.wait_s:
            return []  # let the batch fill up
        reqs = [self.waiting.popleft() for _ in range(min(self.max_batch, len(self.waiting)))]
        t_admit = time.monotonic()
        ctrl = self.factory()
        t0 = time.perf_counter()
        res = self.dec.generate([r.prompt for r in reqs], [r.n_new for r in reqs], controller=ctrl, clock=self.clock)
        t_done = time.monotonic()
        ms = (time.perf_counter() - t0) * 1000
        ttft = res.ttft_ms / 1000 if res.ttft_ms == res.ttft_ms else 0.0
        acc = res.accepted
        ks = [int(k) for k in res.k_used]
        for b, r in enumerate(reqs):
            r.t_admit, r.t_first, r.t_done = t_admit, t_admit + ttft, t_done
            r.tokens = res.tokens[b, :r.n_new].tolist()
            live = (acc[:, b] >= 0).nonzero().flatten().tolist() if acc.numel() else []
            r.passes = len(live)
            r.accepted = int(acc[live, b].sum()) if live else 0
            r.drafted = sum(ks[i] for i in live)
        B = len(reqs)
        self.stats["batches"] += 1
        self.stats["steps"] += res.steps
        self.stats["positions"] += sum(B * (k + 1) for k in ks)  # finished rows are still computed
        if acc.numel():
            live = acc >= 0
            a = acc.clamp_min(0) * live
            self.stats["row_steps"] += int(live.sum())
            self.stats["emitted"] += int((a + live.long()).sum())
            self.stats["accepted"] += int(a.sum())
            self.stats["drafted"] += int((torch.as_tensor(ks)[:, None] * live).sum())
        self.stats["decode_ms"] += ms
        self.stats["finished"] += B
        self.step_log.append(dict(t=t_done, kind="batch", n=B, waiting=len(self.waiting), k=round(sum(ks) / max(len(ks), 1), 3),
                                  m=B, P=max(len(r.prompt) for r in reqs), ms=round(ms, 3)))
        return reqs

    def close(self):
        self.dec.cache = None
