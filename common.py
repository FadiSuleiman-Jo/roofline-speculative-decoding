"""Shared helpers: load the frozen base model, extract its features, read token files.

Everything that touches the base model goes through this file, so the rule
"the base model is frozen and its outputs never change" lives in one place.
"""
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch

DEFAULT_REPO = "Qwen/Qwen3-1.7B-Base"
DEFAULT_MODEL_DIR = "models/Qwen3-1.7B-Base"


# --------------------------------------------------------------------------- misc
def parse_count(s):
    """'20M', '1.5m', '200k', '20e6' or '20000000' -> int."""
    if isinstance(s, (int, float)):
        return int(s)
    s = str(s).strip().lower().replace("_", "")
    mult = 1
    if s.endswith("k"):
        mult, s = 1_000, s[:-1]
    elif s.endswith("m"):
        mult, s = 1_000_000, s[:-1]
    elif s.endswith("b"):
        mult, s = 1_000_000_000, s[:-1]
    return int(float(s) * mult)


def fmt_count(n):
    n = float(n)
    for unit, div in (("B", 1e9), ("M", 1e6), ("k", 1e3)):
        if abs(n) >= div:
            return f"{n / div:.2f}{unit}"
    return f"{int(n)}"


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


class Logger:
    """print() that also appends to a log file."""

    def __init__(self, path=None):
        self.path = path
        if path:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def __call__(self, msg=""):
        print(msg, flush=True)
        if self.path:
            with open(self.path, "a") as f:
                f.write(msg + "\n")


def pick_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def peak_mem_gib(device):
    if device.type != "cuda":
        return float("nan")
    return torch.cuda.max_memory_allocated(device) / 2**30


def hardware_info(device):
    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "device": str(device),
    }
    try:
        import transformers

        info["transformers"] = transformers.__version__
    except Exception:
        pass
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        info.update(gpu=p.name, vram_gib=round(p.total_memory / 2**30, 2),
                    cuda=torch.version.cuda, bf16=torch.cuda.is_bf16_supported())
    return info


# ----------------------------------------------------------------- datasets (HF hub)
# The data scripts call these through the module (common.load_hf_dataset), so the
# offline self-test can swap them for synthetic data.
def load_hf_dataset(path, name, split, streaming, revision="main"):
    from datasets import load_dataset

    return load_dataset(path, name=name, split=split, streaming=streaming, revision=revision)


def dataset_revision(repo, revision="main"):
    """Resolve a dataset revision to its exact commit sha (recorded for reproducibility)."""
    try:
        from huggingface_hub import HfApi

        return HfApi().dataset_info(repo, revision=revision).sha
    except Exception as e:  # offline, rate-limited, ...
        return f"unresolved:{revision} ({type(e).__name__})"


# --------------------------------------------------------------------- base model
def model_meta(model_dir):
    """repo + exact revision written by download_model.py."""
    return load_json(os.path.join(model_dir, "BASE_MODEL.json"), {"repo": model_dir, "revision": "unknown"})


def load_tokenizer(model_dir):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base(model_dir, dtype=torch.bfloat16, device=None):
    """Load the base model frozen: eval mode, no parameter requires grad."""
    from transformers import AutoModelForCausalLM

    device = device or pick_device()
    if device.type == "cpu" and dtype == torch.float16:
        dtype = torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype, attn_implementation="sdpa")
    model.to(device).eval()
    model.requires_grad_(False)
    assert_frozen(model)
    return model, load_tokenizer(model_dir)


def assert_frozen(model):
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n == 0, f"base model has {n} trainable parameters; it must be frozen"


def weight_fingerprint(model):
    """Cheap checksum of a few base tensors, to prove they did not change during training."""
    lm = model.get_output_embeddings().weight
    first = model.get_decoder().layers[0].mlp.down_proj.weight
    last = model.get_decoder().layers[-1].mlp.down_proj.weight
    return [float(t.double().abs().sum()) for t in (lm, first, last)]


def num_layers(model):
    return len(model.get_decoder().layers)


def hidden_size(model):
    return model.get_output_embeddings().weight.shape[1]


def vocab_size(model):
    """Rows of the output layer (can be larger than the tokenizer's vocabulary)."""
    return model.get_output_embeddings().weight.shape[0]


@torch.no_grad()
def base_features(model, input_ids, extra_layers=(), sub_ids=None, want_teacher=False, chunk=1024):
    """One frozen forward pass of the base model.

    Returns a dict with
      h        (B,L,d)  final hidden state after the last norm (what the output layer reads)
      extras   list of (B,L,d) residual-stream outputs of the decoder layers in extra_layers
      greedy   (B,L)    the base model's greedy (argmax) token over the FULL vocabulary
      lse      (B,L)    log-sum-exp of the full-vocabulary logits (to get exact probabilities)
      teacher  (B,L,V') logits restricted to the head vocabulary (only if want_teacher)

    Position t of every tensor is the prediction for token t+1, exactly as in model(ids).logits.
    The full logits are produced chunk by chunk so the (L x 152k) matrix never exists at once.
    """
    dec = model.get_decoder()
    captured = {}

    def make_hook(i):
        def hook(_module, _inp, out):
            captured[i] = out[0] if isinstance(out, (tuple, list)) else out

        return hook

    handles = [dec.layers[i].register_forward_hook(make_hook(i)) for i in extra_layers]
    try:
        out = dec(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    lm_head = model.get_output_embeddings()
    B, L, d = h.shape
    flat = h.reshape(-1, d)
    n = flat.shape[0]
    greedy = torch.empty(n, dtype=torch.long, device=h.device)
    lse = torch.empty(n, dtype=torch.float32, device=h.device)
    teacher = None
    if want_teacher:
        vs = lm_head.weight.shape[0] if sub_ids is None else sub_ids.numel()
        teacher = torch.empty(n, vs, dtype=h.dtype, device=h.device)
    for s in range(0, n, chunk):
        lg = lm_head(flat[s:s + chunk])
        greedy[s:s + chunk] = lg.argmax(-1)
        lse[s:s + chunk] = torch.logsumexp(lg.float(), dim=-1)
        if want_teacher:
            teacher[s:s + chunk] = lg if sub_ids is None else lg.index_select(1, sub_ids)
        del lg
    return {
        "h": h,
        "extras": [captured[i] for i in extra_layers],
        "greedy": greedy.view(B, L),
        "lse": lse.view(B, L),
        "teacher": None if teacher is None else teacher.view(B, L, -1),
    }


@torch.no_grad()
def check_feature_path(model, tok, device, log=print):
    """Confirm that lm_head(decoder(x).last_hidden_state) reproduces model(x).logits.

    The heads read the same hidden state the output layer reads, so this must hold.
    """
    ids = tok("The quick brown fox jumps over the lazy dog. 12 + 30 = 42.", return_tensors="pt").input_ids.to(device)
    ref = model(input_ids=ids, use_cache=False).logits.float()
    f = base_features(model, ids)
    ours = model.get_output_embeddings()(f["h"]).float()
    err = (ref - ours).abs().max().item()
    same_argmax = bool((ref.argmax(-1) == f["greedy"]).all())
    log(f"feature path check: max |logit diff| = {err:.3e}, greedy tokens identical = {same_argmax}")
    if not same_argmax or err > 1e-2 * max(1.0, ref.abs().max().item()):
        raise RuntimeError("decoder + lm_head does not reproduce the model's logits; the heads would read the wrong hidden state")


# --------------------------------------------------------------------- token files
def read_tokens(path):
    return np.memmap(path, dtype=np.uint32, mode="r")


class TokenBlocks:
    """Fixed-length blocks of a uint32 token file, visited in a seeded random order.

    Block i of the training stream is a pure function of (seed, i), so a resumed run
    sees exactly the same batches as an uninterrupted one.
    """

    def __init__(self, path, seq_len, seed=0):
        self.data = read_tokens(path)
        self.L = seq_len
        self.n_blocks = len(self.data) // seq_len
        if self.n_blocks == 0:
            raise ValueError(f"{path} has fewer than {seq_len} tokens")
        self.seed = seed
        self._perm = (None, None)

    def _block(self, i):
        epoch, j = divmod(i, self.n_blocks)
        if self._perm[0] != epoch:
            self._perm = (epoch, np.random.default_rng(self.seed + 1000 * epoch).permutation(self.n_blocks))
        return int(self._perm[1][j])

    def batch(self, start, count):
        rows = []
        for i in range(start, start + count):
            b = self._block(i)
            rows.append(np.asarray(self.data[b * self.L:(b + 1) * self.L], dtype=np.int64))
        return torch.from_numpy(np.stack(rows))

    def sequential(self, count):
        """First `count` blocks in file order (used for held-out evaluation)."""
        count = min(count, self.n_blocks)
        arr = np.asarray(self.data[:count * self.L], dtype=np.int64).reshape(count, self.L)
        return torch.from_numpy(arr)


def repeated_ngram_fraction(ids, n=4):
    """Share of n-grams that already appeared earlier in the same sequence (loop detector)."""
    seen, rep, tot = set(), 0, 0
    for i in range(len(ids) - n + 1):
        g = tuple(ids[i:i + n])
        tot += 1
        if g in seen:
            rep += 1
        seen.add(g)
    return rep / tot if tot else 0.0


def cosine_with_warmup(step, total, warmup, min_ratio):
    if step < warmup:
        return (step + 1) / max(1, warmup)
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def slug(s):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)
