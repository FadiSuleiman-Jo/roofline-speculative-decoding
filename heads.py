"""MTP draft heads (Medusa-style) and their head vocabulary.

A head never writes into the base model. It reads the base model's final hidden
state h_t (optionally fused with two earlier layers) and predicts token t+1+k:

    head k:  h_t -> ResBlock(s) -> frozen output layer (sliced to the head vocabulary)
                                -> token at position t+1+k     (k = 1..K)

The base model itself provides token t+1, so K heads give a draft of up to K tokens.
Every ResBlock and the layer-fusion projection start at zero, so at step 0 each head
simply repeats the base model's next-token prediction (Medusa-1 initialisation).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

FORMAT = "mtp-heads-v1"

# Each variant = one teaching method. They all share the same base forward pass.
VARIANTS = {
    "raw_ce": dict(
        loss="ce_data", multi_layer=False, head_layers=1,
        about="Medusa-1: cross-entropy on the real text token at t+1+k"),
    "self_ce": dict(
        loss="ce_greedy", multi_layer=False, head_layers=1,
        about="hard self-distillation: cross-entropy on the base model's own greedy token"),
    "teacher_kl": dict(
        loss="kl", multi_layer=False, head_layers=1,
        about="soft distillation: match the base model's full next-token distribution (KL)"),
    "teacher_kl_ml": dict(
        loss="kl", multi_layer=True, head_layers=1,
        about="teacher_kl + input fused from layers at 1/3, 2/3 depth and the last layer (EAGLE-3 style)"),
    "teacher_kl_deep": dict(
        loss="kl", multi_layer=False, head_layers=2,
        about="teacher_kl with two residual blocks per head"),
}
DEFAULT_VARIANTS = ["raw_ce", "self_ce", "teacher_kl", "teacher_kl_ml"]


def extra_layer_ids(n_layers):
    """Decoder layers whose outputs feed the multi-layer variant (1/3 and 2/3 depth)."""
    if n_layers < 3:
        raise ValueError("multi-layer heads need a base model with at least 3 layers")
    return [n_layers // 3 - 1, 2 * n_layers // 3 - 1]


class ResBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.linear = nn.Linear(d, d)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        self.act = nn.SiLU()

    def forward(self, x):
        return x + self.act(self.linear(x))


class LayerFusion(nn.Module):
    """h_final + W [rmsnorm(h_a); rmsnorm(h_b); h_final], with W starting at zero."""

    def __init__(self, d, n_extra):
        super().__init__()
        self.norms = nn.ModuleList(nn.RMSNorm(d, eps=1e-6) for _ in range(n_extra))
        self.proj = nn.Linear((n_extra + 1) * d, d, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, h, extras):
        x = torch.cat([norm(e) for norm, e in zip(self.norms, extras)] + [h], dim=-1)
        return h + self.proj(x)


class MTPHeads(nn.Module):
    def __init__(self, hidden_size, num_heads, head_layers=1, multi_layer=False, n_extra=2):
        super().__init__()
        self.config = dict(hidden_size=hidden_size, num_heads=num_heads, head_layers=head_layers,
                           multi_layer=multi_layer, n_extra=n_extra)
        self.fusion = LayerFusion(hidden_size, n_extra) if multi_layer else None
        self.heads = nn.ModuleList(
            nn.Sequential(*[ResBlock(hidden_size) for _ in range(head_layers)]) for _ in range(num_heads))

    @property
    def num_heads(self):
        return len(self.heads)

    def forward(self, h, extras=None, k=None):
        """h: (..., d) final hidden states. Returns a list of k (default all) tensors (..., d)."""
        if self.fusion is not None:
            h = self.fusion(h, extras)
        heads = self.heads if k is None else self.heads[:k]
        return [head(h) for head in heads]


class HeadVocab:
    """The heads' output layer: the base model's frozen output layer, optionally sliced to
    a subset of token ids (the head vocabulary). The base model always keeps its full vocabulary."""

    def __init__(self, lm_head, sub_ids=None):
        w, b = lm_head.weight, lm_head.bias
        self.full_size = w.shape[0]
        device = w.device
        if sub_ids is None:
            self.ids = None
            self.W, self.b = w, b
            self.lookup = torch.arange(self.full_size, device=device)
        else:
            self.ids = sub_ids.to(device=device, dtype=torch.long)
            self.W = w.detach().index_select(0, self.ids).contiguous()
            self.b = None if b is None else b.detach().index_select(0, self.ids).contiguous()
            self.lookup = torch.full((self.full_size,), -1, dtype=torch.long, device=device)
            self.lookup[self.ids] = torch.arange(self.ids.numel(), device=device)
        self.size = self.W.shape[0]

    def logits(self, x):
        return F.linear(x.to(self.W.dtype), self.W, self.b)

    def to_full(self, idx):
        return idx if self.ids is None else self.ids[idx]

    def to_sub(self, full_ids):
        """full-vocabulary ids -> head-vocabulary index, or -1 when the token is not in it."""
        return self.lookup[full_ids]


def load_head_vocab(path):
    """'full' / None -> full vocabulary; otherwise a saved LongTensor of sorted token ids."""
    if path in (None, "", "full", "none"):
        return None
    obj = torch.load(path, map_location="cpu")
    ids = obj["ids"] if isinstance(obj, dict) else obj
    return ids.long()


def save_heads(path, module, variant, spec, vocab_ids, base_meta, extra_layers, extra=None):
    payload = {
        "format": FORMAT,
        "variant": variant,
        "spec": spec,
        "config": module.config,
        "extra_layers": list(extra_layers),
        "head_vocab_ids": None if vocab_ids is None else vocab_ids.cpu(),
        "base_model": base_meta,
        "state_dict": {k: v.detach().cpu() for k, v in module.state_dict().items()},
    }
    if extra:
        payload.update(extra)
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    import os

    os.replace(tmp, path)


def load_heads(path, base_model, dtype=None, device=None):
    """Load exported heads for inference. Returns (heads, HeadVocab, payload)."""
    p = torch.load(path, map_location="cpu", weights_only=False)
    assert p.get("format") == FORMAT, f"{path} is not an {FORMAT} file"
    lm_head = base_model.get_output_embeddings()
    device = device or lm_head.weight.device
    dtype = dtype or lm_head.weight.dtype
    m = MTPHeads(**p["config"])
    m.load_state_dict(p["state_dict"])
    m.to(device=device, dtype=dtype).eval().requires_grad_(False)
    vocab = HeadVocab(lm_head, p["head_vocab_ids"])
    return m, vocab, p


@torch.no_grad()
def propose(heads, vocab, h_last, extras_last=None, k=None, return_probs=False):
    """Draft tokens from the hidden state at the last verified position.

    h_last: (B, d); extras_last: list of (B, d) for the multi-layer variant.
    Returns full-vocabulary token ids (B, k) for positions t+2 .. t+1+k (greedy drafts),
    and, if return_probs, the head distributions over the head vocabulary (B, k, V').
    """
    outs = heads(h_last, extras_last, k=k)
    logits = torch.stack([vocab.logits(o) for o in outs], dim=1).float()
    draft = vocab.to_full(logits.argmax(-1))
    if return_probs:
        return draft, logits.softmax(-1)
    return draft
