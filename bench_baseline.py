#!/usr/bin/env python3
"""Baseline for Project 07: plain autoregressive decoding of the frozen base model,
and the cost of verifying drafted tokens. Self-contained: needs only torch, transformers, numpy.

  Part A  correctness, float32 (skip with --skip_check)
          - our batched KV-cache decoding loop reproduces Hugging Face generate() token for token
          - one forward pass over k+1 tokens gives the same greedy tokens as k+1 single steps
            (the property speculative decoding relies on); also reported in bfloat16, for information
          - cropping the KV cache and re-feeding tokens gives the same logits
  Part B  autoregressive baseline, bfloat16: for each prompt group and batch size,
          time to first token (TTFT), per-step latency (median / p95), tokens/s, peak memory
  Part C  verification cost, bfloat16: T(B,k) = one forward pass over k+1 tokens with a KV cache of
          --context tokens, plus the draft-head cost D(B,k). Their ratio to a normal step,
              break-even(B,k) = (T(B,k) + D(B,k)) / T(B,0),
          is how many tokens per pass a k-token draft must average to beat plain decoding.
          The whole table is measured --verify_rounds times; the median round is reported, with the range.

GPU memory. On Windows / WSL the NVIDIA driver does not fail when the GPU is full: it quietly moves
the overflow into system RAM ("sysmem fallback"), and that configuration then runs 10-100x slower
with no error. So PyTorch is capped at the GPU memory that is free at start minus --mem_reserve_gib
(or at --mem_cap_gib). A configuration that needs more raises out-of-memory, is recorded as "OOM",
and larger batch sizes of that prompt group are skipped. Cached memory is released between configurations.

Inputs (from the qwen_heads pipeline):
  models/Qwen3-1.7B-Base/        base model (+ BASE_MODEL.json with the pinned commit, optional)
  data/eval_sets.pt              prompt groups (make_eval_sets.py)
  data/val.bin                   held-out uint32 tokens, contexts for Part A and C (prepare_data.py)
  vocab/head_vocab.pt            head vocabulary for the draft-cost timing (optional; full vocabulary if absent)

    python bench_baseline.py                      # ~10 minutes; writes results/*.csv
"""
import argparse
import csv
import gc
import json
import os
import statistics
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_MODEL_DIR = "models/Qwen3-1.7B-Base"


# ------------------------------------------------------------------- utilities
class Logger:
    """print() that also appends to a log file."""

    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def __call__(self, msg=""):
        print(msg, flush=True)
        with open(self.path, "a") as f:
            f.write(msg + "\n")


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)


def pick_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def peak_mem_gib(device):
    return torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else float("nan")


def peak_reserved_gib(device):
    """Memory PyTorch actually took from the GPU (allocated + its cache): what has to fit in VRAM."""
    return torch.cuda.max_memory_reserved(device) / 2**30 if device.type == "cuda" else float("nan")


def free_memory(device):
    """Return cached blocks to the driver, so one configuration's leftovers can't push the next one
    out of VRAM, and start its peak-memory count from zero."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def cap_gpu_memory(device, cap_gib, reserve_gib):
    """Limit PyTorch to physical GPU memory (see the module docstring). cap_gib None = free memory at
    start minus reserve_gib; 0 = no cap. Returns what was measured and set, in GiB."""
    if device.type != "cuda":
        return {}
    torch.zeros(1, device=device)  # create the CUDA context first: it takes memory outside PyTorch
    # set_per_process_memory_fraction needs a GPU number: plain "cuda" means the current GPU
    idx = device.index if device.index is not None else torch.cuda.current_device()
    free, total = torch.cuda.mem_get_info(idx)
    info = {"total_gib": round(total / 2**30, 2), "free_at_start_gib": round(free / 2**30, 2), "cap_gib": None}
    if cap_gib is not None and cap_gib <= 0:
        return info
    cap = free - reserve_gib * 2**30 if cap_gib is None else cap_gib * 2**30
    cap = min(max(cap, 0.25 * total), total)
    torch.cuda.set_per_process_memory_fraction(cap / total, idx)
    info["cap_gib"] = round(cap / 2**30, 2)
    return info


def hardware_info(device):
    import transformers

    info = {"python": sys.version.split()[0], "torch": torch.__version__,
            "transformers": transformers.__version__, "device": str(device)}
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        info.update(gpu=p.name, vram_gib=round(p.total_memory / 2**30, 2), cuda=torch.version.cuda,
                    bf16=torch.cuda.is_bf16_supported())
    return info


def model_meta(model_dir):
    path = os.path.join(model_dir, "BASE_MODEL.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"repo": model_dir, "revision": "unknown"}


def load_base(model_dir, dtype, device, attn="sdpa"):
    """Load the base model frozen: eval mode, no parameter requires grad. attn: "sdpa" (Hugging Face)
    or "sdpa_fold" (same attention without copying the KV cache for masked passes, fast_attention.py)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype, attn_implementation="sdpa")
    model.to(device).eval().requires_grad_(False)
    if attn != "sdpa":
        import fast_attention
        fast_attention.use(model, attn)
    return model, tok


def read_blocks(path, seq_len, count):
    """First `count` blocks of `seq_len` tokens from a uint32 token file."""
    data = np.memmap(path, dtype=np.uint32, mode="r")
    count = min(count, len(data) // seq_len)
    return torch.from_numpy(np.asarray(data[:count * seq_len], dtype=np.int64).reshape(count, seq_len))


def pct(xs, q):
    return float(np.percentile(np.asarray(xs), q)) if xs else float("nan")


class Clock:
    """CUDA events on the GPU (no synchronisation inside the timed loop), perf_counter on the CPU."""

    def __init__(self, device):
        self.cuda = device.type == "cuda"
        self.device = device

    def mark(self):
        if self.cuda:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            return e
        return time.perf_counter()

    def ms(self, a, b):
        return a.elapsed_time(b) if self.cuda else (b - a) * 1000.0

    def sync(self):
        if self.cuda:
            torch.cuda.synchronize(self.device)


# ------------------------------------------------------------------ KV cache
def crop_cache(cache, new_len):
    """Drop cached positions beyond new_len (what speculative decoding does after a rejection)."""
    n = cache.get_seq_length() - new_len
    if n > 0:
        cache.crop(-n)  # transformers 5.x: a negative count removes that many tokens from the end


def kv_bytes(cache):
    try:
        return sum(l.keys.numel() * l.keys.element_size() + l.values.numel() * l.values.element_size()
                   for l in cache.layers)
    except Exception:
        return float("nan")


def kv_bytes_per_token(model):
    c = model.config
    head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    kv_heads = getattr(c, "num_key_value_heads", None) or c.num_attention_heads
    return 2 * c.num_hidden_layers * kv_heads * head_dim * next(model.parameters()).element_size()


# ------------------------------------------------------------------- decoding
def left_pad(rows, pad_id, device):
    L = max(len(r) for r in rows)
    ids = torch.full((len(rows), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), L), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, L - len(r):] = torch.as_tensor(r)
        mask[i, L - len(r):] = 1
    return ids.to(device), mask.to(device)


@torch.no_grad()
def forward_tokens(model, ids, mask, pos, cache=None, logits=True):
    """Decoder forward (optionally on top of a cache) + output layer on every new position.
    Prefills pass logits=False: (B x 512 x 152k) logits would need ~10 GB at batch 64."""
    out = model.get_decoder()(input_ids=ids, attention_mask=mask, position_ids=pos,
                              past_key_values=cache, use_cache=True)
    lg = model.get_output_embeddings()(out.last_hidden_state) if logits else None
    return out.past_key_values, lg


@torch.no_grad()
def generate_ar(model, ids, mask, new_tokens, clock=None):
    """Greedy autoregressive decoding of a left-padded batch. Never stops early, so every
    run produces exactly new_tokens tokens. Returns tokens (B, N), timing marks and the cache."""
    dec, lm = model.get_decoder(), model.get_output_embeddings()
    marks = [clock.mark()] if clock else []
    pos = (mask.cumsum(-1) - 1).clamp(min=0)  # positions from the mask, as HF generate does
    out = dec(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True)
    cache = out.past_key_values
    tok = lm(out.last_hidden_state[:, -1]).argmax(-1)  # only the last position needs logits
    if clock:
        marks.append(clock.mark())
    toks = [tok]
    next_pos = pos[:, -1]
    for _ in range(new_tokens - 1):
        mask = torch.cat([mask, mask.new_ones(mask.shape[0], 1)], dim=1)
        next_pos = next_pos + 1
        out = dec(input_ids=tok[:, None], attention_mask=mask, position_ids=next_pos[:, None],
                  past_key_values=cache, use_cache=True)
        tok = lm(out.last_hidden_state[:, -1]).argmax(-1)
        toks.append(tok)
        if clock:
            marks.append(clock.mark())
    return torch.stack(toks, dim=1), marks, cache


# ------------------------------------------------- draft heads (timing only)
class ResBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.linear = nn.Linear(d, d)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x):
        return x + F.silu(self.linear(x))


class DraftHeads(nn.Module):
    """Same shape and cost as the trained Medusa-style heads: one residual block per head, then the
    base model's frozen output layer sliced to the head vocabulary. Weights don't affect timing."""

    def __init__(self, lm_head, num_heads, sub_ids=None):
        super().__init__()
        d = lm_head.weight.shape[1]
        self.heads = nn.ModuleList(ResBlock(d) for _ in range(num_heads))
        w = lm_head.weight.detach()
        self.ids = None if sub_ids is None else sub_ids.to(w.device)
        self.W = w if sub_ids is None else w.index_select(0, self.ids).contiguous()

    @torch.no_grad()
    def propose(self, h_last, k):
        logits = torch.stack([F.linear(head(h_last), self.W) for head in self.heads[:k]], dim=1)
        idx = logits.argmax(-1)
        return idx if self.ids is None else self.ids[idx]


def load_head_vocab(path):
    if not path or not os.path.exists(path):
        return None
    obj = torch.load(path, map_location="cpu")
    return (obj["ids"] if isinstance(obj, dict) else obj).long()


# ------------------------------------------------------------------- part A
@torch.no_grad()
def check_against_generate(model, tok, prompts, new_tokens, device):
    """Token-for-token comparison with HF generate (up to and including the first EOS)."""
    ids, mask = left_pad(prompts, tok.pad_token_id, device)
    ours, _, _ = generate_ar(model, ids, mask, new_tokens)
    ref = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=new_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id)[:, ids.shape[1]:]
    same, total = 0, 0
    for b in range(ids.shape[0]):
        r = ref[b].tolist()
        n = r.index(tok.eos_token_id) + 1 if tok.eos_token_id in r else len(r)
        same += sum(int(x == y) for x, y in zip(r[:n], ours[b, :n].tolist()))
        total += n
    return same, total


@torch.no_grad()
def check_multi_vs_single(model, blocks, context, k, device):
    """Greedy tokens from one (k+1)-token pass vs k+1 single-token passes, after the same prefix;
    also checks that crop + re-feed reproduces the logits. Returns (matches, total, crop_ok)."""
    B = blocks.shape[0]
    same, total, crop_ok = 0, 0, True
    for start in range(0, blocks.shape[1] - context - k - 1, max(1, (blocks.shape[1] - context) // 4)):
        x = blocks[:, start:start + context + k + 1].to(device)
        ones = torch.ones_like(x)
        ar = torch.arange(x.shape[1], device=device).expand(B, -1)
        cache, _ = forward_tokens(model, x[:, :context], ones[:, :context], ar[:, :context], logits=False)
        sl = slice(context, context + k + 1)
        cache, multi = forward_tokens(model, x[:, sl], ones[:, :context + k + 1], ar[:, sl], cache)
        crop_cache(cache, context)
        cache, multi2 = forward_tokens(model, x[:, sl], ones[:, :context + k + 1], ar[:, sl], cache)
        crop_ok &= bool(torch.allclose(multi.float(), multi2.float(), atol=1e-3 * max(1.0, float(multi.abs().max()))))
        crop_cache(cache, context)
        single = []
        for j in range(k + 1):
            p = context + j
            cache, lg = forward_tokens(model, x[:, p:p + 1], ones[:, :p + 1], ar[:, p:p + 1], cache)
            single.append(lg[:, 0])
        single = torch.stack(single, 1)
        same += int((multi.argmax(-1) == single.argmax(-1)).sum())
        total += multi.shape[0] * multi.shape[1]
    return same, total, crop_ok


# ------------------------------------------------------------------- part C
@torch.no_grad()
def verify_cost(model, sub_ids, blocks, B, context, ks, reps, warmup, clock, device, num_heads):
    """Median ms of one (k+1)-token forward on a context-token cache, and of drafting k tokens."""
    x = blocks[:B, :context + max(ks) + 1].to(device)
    ones = torch.ones_like(x)
    ar = torch.arange(x.shape[1], device=device).expand(B, -1)
    cache, _ = forward_tokens(model, x[:, :context], ones[:, :context], ar[:, :context], logits=False)
    dtype = next(model.parameters()).dtype
    heads = DraftHeads(model.get_output_embeddings(), num_heads, sub_ids).to(device=device, dtype=dtype).eval()
    h_last = torch.randn(B, model.get_output_embeddings().weight.shape[1], device=device, dtype=dtype)
    rows = []
    for k in ks:
        sl = slice(context, context + k + 1)
        t_ver, t_draft = [], []
        for r in range(warmup + reps):
            a = clock.mark()
            cache, _ = forward_tokens(model, x[:, sl], ones[:, :context + k + 1], ar[:, sl], cache)
            b = clock.mark()
            if k > 0:
                heads.propose(h_last, k)
            c = clock.mark()
            clock.sync()
            crop_cache(cache, context)
            if r >= warmup:
                t_ver.append(clock.ms(a, b))
                t_draft.append(clock.ms(b, c) if k > 0 else 0.0)
        rows.append(dict(B=B, k=k, context=context, verify_ms=statistics.median(t_ver), verify_p90_ms=pct(t_ver, 90),
                         draft_ms=statistics.median(t_draft)))
    base = rows[0]["verify_ms"] if rows[0]["k"] == 0 else float("nan")
    for r in rows:
        r["break_even_tokens_per_pass"] = (r["verify_ms"] + r["draft_ms"]) / base
        r["max_tokens_per_pass"] = r["k"] + 1
    return rows


def aggregate_rounds(raw):
    """One row per (B, k): medians over the rounds, and the lowest / highest break-even seen.
    Each round's break-even uses that round's own plain step, so slow drift between rounds cancels."""
    out = []
    for B in sorted({r["B"] for r in raw}):
        for k in sorted({r["k"] for r in raw if r["B"] == B}):
            rr = [r for r in raw if r["B"] == B and r["k"] == k]
            be = [r["break_even_tokens_per_pass"] for r in rr]
            med = lambda key: statistics.median(r[key] for r in rr)
            out.append(dict(B=B, k=k, context=rr[0]["context"], verify_ms=med("verify_ms"),
                            verify_p90_ms=med("verify_p90_ms"), draft_ms=med("draft_ms"),
                            break_even_tokens_per_pass=statistics.median(be), break_even_min=min(be),
                            break_even_max=max(be), max_tokens_per_pass=k + 1, rounds=len(rr)))
    return out


# ---------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--head_vocab", default="vocab/head_vocab.pt")
    ap.add_argument("--out", default="results")
    ap.add_argument("--groups", nargs="+", default=None, help="prompt groups (default: every group in eval_sets.pt)")
    ap.add_argument("--batch_sizes", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--new_tokens", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--context", type=int, default=512, help="KV-cache length for the verification-cost table")
    ap.add_argument("--ks", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="draft lengths (0 = plain step)")
    ap.add_argument("--num_heads", type=int, default=4)
    ap.add_argument("--verify_reps", type=int, default=20)
    ap.add_argument("--verify_rounds", type=int, default=3, help="measure the whole cost table this many times")
    ap.add_argument("--mem_cap_gib", type=float, default=None,
                    help="cap PyTorch's GPU memory at this many GiB (default: free at start - --mem_reserve_gib; 0 = no cap)")
    ap.add_argument("--mem_reserve_gib", type=float, default=0.5,
                    help="GPU memory left for the driver and other programs when the cap is automatic")
    ap.add_argument("--attn", choices=["sdpa", "sdpa_fold"], default="sdpa",
                    help="attention: Hugging Face sdpa, or sdpa_fold (no KV-cache copy for masked passes)")
    ap.add_argument("--skip_check", action="store_true")
    ap.add_argument("--check_tokens", type=int, default=32)
    args = ap.parse_args(argv)
    args.ks = sorted(set(args.ks) | {0})
    args.batch_sizes = sorted(set(args.batch_sizes))
    os.makedirs(args.out, exist_ok=True)
    log = Logger(os.path.join(args.out, "baseline.log"))
    device = pick_device()
    clock = Clock(device)
    hw = hardware_info(device)
    log(f"\n===== {now()}  bench_baseline.py\nhardware: {hw}\nattention: {args.attn}")
    mem = cap_gpu_memory(device, args.mem_cap_gib, args.mem_reserve_gib)
    hw["memory"] = mem
    if mem:
        log(f"GPU memory: {mem['total_gib']:.2f} GiB, {mem['free_at_start_gib']:.2f} GiB free at start; PyTorch "
            + (f"capped at {mem['cap_gib']:.2f} GiB" if mem["cap_gib"] else "NOT capped (--mem_cap_gib 0)"))
        if mem["total_gib"] - mem["free_at_start_gib"] > 1.5:
            log(f"  note: {mem['total_gib'] - mem['free_at_start_gib']:.1f} GiB is already in use by other programs "
                "(browser, games, other notebooks); closing them leaves more room for large batches")

    evsets = torch.load(os.path.join(args.data_dir, "eval_sets.pt"), weights_only=False)["sets"]
    args.groups = args.groups or list(evsets)
    prompts = {g: [s[:st + 1].tolist() for s, st in zip(evsets[g]["seqs"], evsets[g]["starts"])] for g in args.groups}
    val = read_blocks(os.path.join(args.data_dir, "val.bin"), args.context + max(args.ks) + 64, max(args.batch_sizes))
    meta = {"created": now(), "hardware": hw, "base_model": model_meta(args.model_dir), "args": vars(args)}

    # ---- Part A: correctness in float32
    if not args.skip_check:
        log("\nPart A: correctness (float32)")
        model, tok = load_base(args.model_dir, torch.float32, device, args.attn)
        mixed = [prompts[args.groups[0]][0], prompts[args.groups[-1]][0][:40], prompts[args.groups[0]][1][:7],
                 prompts[args.groups[-1]][1]]
        ctx = min(args.context, val.shape[1] // 2)
        s1, t1 = check_against_generate(model, tok, mixed[:1], args.check_tokens, device)
        s4, t4 = check_against_generate(model, tok, mixed, args.check_tokens, device)
        sm, tm, crop_ok = check_multi_vs_single(model, val[:4], ctx, max(args.ks), device)
        log(f"  our loop == HF generate, batch 1            : {s1}/{t1} tokens identical")
        log(f"  our loop == HF generate, batch 4 mixed len  : {s4}/{t4} tokens identical")
        log(f"  {max(args.ks) + 1}-token pass == single steps (greedy)   : {sm}/{tm} identical")
        log(f"  KV-cache crop + re-feed gives same logits    : {crop_ok}")
        del model
        free_memory(device)
        model, tok = load_base(args.model_dir, torch.bfloat16, device, args.attn)
        sb, tb, _ = check_multi_vs_single(model, val[:4], ctx, max(args.ks), device)
        log(f"  same check in bfloat16 (information only)    : {sb}/{tb} identical ({sb / max(tb, 1):.1%})")
        meta["check"] = {"generate_bs1": [s1, t1], "generate_bs4_mixed": [s4, t4], "multi_vs_single_fp32": [sm, tm],
                         "crop_ok": crop_ok, "multi_vs_single_bf16": [sb, tb],
                         "passed": s1 == t1 and s4 == t4 and sm == tm and crop_ok}
        log("  -> " + ("PASSED" if meta["check"]["passed"] else "FAILED"))
    else:
        model, tok = load_base(args.model_dir, torch.bfloat16, device, args.attn)
    kvt = kv_bytes_per_token(model)
    log(f"\nKV cache: {kvt / 1024:.1f} KiB per token (bfloat16)")
    meta["kv_bytes_per_token"] = kvt

    # ---- Part B: autoregressive baseline
    log(f"\nPart B: autoregressive baseline (bfloat16, greedy, {args.new_tokens} new tokens, {args.repeats} repeats)")
    ar_path = os.path.join(args.out, "baseline_ar.csv")
    fields = ["group", "batch", "repeat", "status", "prompt_tokens_mean", "ttft_ms", "step_med_ms", "step_p95_ms",
              "decode_tok_s", "e2e_tok_s", "peak_mem_gib", "kv_cache_gib", "padded_len", "pad_fraction",
              "kv_needed_gib", "peak_reserved_gib"]
    summary = []
    cap = mem.get("cap_gib")
    with open(ar_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for g in args.groups:
            too_big = None  # smallest batch size of this group that did not fit
            for B in args.batch_sizes:
                rows = [prompts[g][i % len(prompts[g])] for i in range(B)]
                plen = sum(len(r) for r in rows) / B
                L = max(len(r) for r in rows)
                # left padding: every row's cache is as long as the longest prompt, plus the new tokens
                info = dict(group=g, batch=B, prompt_tokens_mean=round(plen, 1), padded_len=L,
                            pad_fraction=round(1 - plen / L, 3),
                            kv_needed_gib=round(B * (L + args.new_tokens) * kvt / 2**30, 3))
                if too_big is not None:
                    w.writerow(dict(info, repeat=-1, status="skipped"))
                    summary.append(dict(info, status="skipped"))
                    log(f"  {g:<9} batch {B:>3}: skipped, batch {too_big} already did not fit")
                    continue
                res, oom = [], False
                free_memory(device)
                try:
                    ids, mask = left_pad(rows, tok.pad_token_id, device)
                    generate_ar(model, ids, mask, min(16, args.new_tokens))  # warm-up
                    clock.sync()
                    for rep in range(args.repeats):
                        _, marks, cache = generate_ar(model, ids, mask, args.new_tokens, clock)
                        clock.sync()
                        ttft = clock.ms(marks[0], marks[1])
                        steps = [clock.ms(marks[i], marks[i + 1]) for i in range(1, len(marks) - 1)]
                        r = dict(info, repeat=rep, ttft_ms=round(ttft, 2), step_med_ms=round(statistics.median(steps), 3),
                                 step_p95_ms=round(pct(steps, 95), 3),
                                 decode_tok_s=round(B * len(steps) / (sum(steps) / 1000), 1),
                                 e2e_tok_s=round(B * args.new_tokens / ((ttft + sum(steps)) / 1000), 1),
                                 peak_mem_gib=round(peak_mem_gib(device), 3),
                                 kv_cache_gib=round(kv_bytes(cache) / 2**30, 3),
                                 peak_reserved_gib=round(peak_reserved_gib(device), 3))
                        # without a cap, more reserved memory than was free means the driver spilled to system RAM
                        r["status"] = ("over_vram" if mem and cap is None and
                                       r["peak_reserved_gib"] > mem["free_at_start_gib"] else "ok")
                        del cache, marks
                        w.writerow(r)
                        res.append(r)
                except torch.cuda.OutOfMemoryError:
                    oom = True
                ids = mask = None
                free_memory(device)  # after the except block, so the failed attempt's tensors are gone
                if oom:
                    too_big = B
                    w.writerow(dict(info, repeat=-1, status="OOM"))
                    summary.append(dict(info, status="OOM"))
                    log(f"  {g:<9} batch {B:>3}: does not fit in GPU memory"
                        + (f" (cap {cap:.2f} GiB)" if cap else "") + f": prompts padded to {L} tokens, "
                        f"KV cache alone {info['kv_needed_gib']:.2f} GiB -> recorded as OOM")
                    continue
                med = lambda key: statistics.median(r[key] for r in res)
                status = "over_vram" if any(r["status"] == "over_vram" for r in res) else "ok"
                summary.append(dict(info, status=status, prompt_tokens=plen, ttft_ms=med("ttft_ms"),
                                    step_ms=med("step_med_ms"), step_p95_ms=med("step_p95_ms"),
                                    decode_tok_s=med("decode_tok_s"), peak_mem_gib=med("peak_mem_gib"),
                                    peak_reserved_gib=med("peak_reserved_gib")))
                log(f"  {g:<9} batch {B:>3}: prompt {plen:5.0f} tok (padded {L:>4}) | TTFT {med('ttft_ms'):8.1f} ms | "
                    f"step {med('step_med_ms'):6.2f} ms (p95 {med('step_p95_ms'):6.2f}) | {med('decode_tok_s'):8.1f} tok/s"
                    f" | peak {med('peak_mem_gib'):.2f} GiB" + ("  ** OVER VRAM: spilled to system RAM, not valid **"
                                                              if status == "over_vram" else ""))
    meta["ar_summary"] = summary

    # ---- Part C: verification cost
    log(f"\nPart C: verification cost at a {args.context}-token context (bfloat16, median of {args.verify_reps} "
        f"passes, whole table measured {args.verify_rounds} times)")
    sub_ids = load_head_vocab(args.head_vocab)
    log(f"  draft heads: {args.num_heads} x one residual block, output over "
        f"{'the full vocabulary' if sub_ids is None else f'{sub_ids.numel():,} head-vocabulary tokens'}")
    raw, c_oom = [], set()
    for rnd in range(args.verify_rounds):
        for B in args.batch_sizes:
            if B in c_oom:
                continue
            oom = False
            free_memory(device)
            try:
                rows = verify_cost(model, sub_ids, val, B, args.context, args.ks, args.verify_reps, 5, clock, device,
                                   max(args.num_heads, max(args.ks)))
            except torch.cuda.OutOfMemoryError:
                oom = True
            free_memory(device)
            if oom:
                c_oom.add(B)
                log(f"  batch {B}: does not fit in GPU memory at a {args.context}-token context")
                continue
            raw += [dict(r, round=rnd) for r in rows]
        log(f"  round {rnd + 1}/{args.verify_rounds} done")
    if not raw:
        raise SystemExit("Part C: no batch size fit in GPU memory")
    with open(os.path.join(args.out, "verify_cost_rounds.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(raw[0]))
        w.writeheader()
        w.writerows(raw)
    vrows = aggregate_rounds(raw)
    with open(os.path.join(args.out, "verify_cost.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(vrows[0]))
        w.writeheader()
        w.writerows(vrows)
    ks = args.ks
    log("  time of one pass checking k drafted tokens, ms (verify + draft heads), median round:")
    log("  " + f"{'batch':>6}" + "".join(f"{'k=' + str(k):>16}" for k in ks))
    for B in args.batch_sizes:
        rr = {r["k"]: r for r in vrows if r["B"] == B}
        if rr:
            log("  " + f"{B:>6}" + "".join(f"{rr[k]['verify_ms']:>8.2f} + {rr[k]['draft_ms']:<5.2f}" for k in ks))
    log("  break-even tokens per pass (a k-token draft must average more than this to be faster),")
    log("  median round [lowest - highest round]:")
    log("  " + f"{'batch':>6}" + "".join(f"{'k=' + str(k):>22}" for k in ks if k))
    noisy = []
    for B in args.batch_sizes:
        rr = {r["k"]: r for r in vrows if r["B"] == B}
        if rr:
            log("  " + f"{B:>6}" + "".join(f"{rr[k]['break_even_tokens_per_pass']:>8.2f} [{rr[k]['break_even_min']:.2f}-"
                                          f"{rr[k]['break_even_max']:.2f}] of {k + 1}" for k in ks if k))
            noisy += [(B, k) for k in ks if k and rr[k]["break_even_max"] - rr[k]["break_even_min"] > 0.1]
    if noisy:
        log(f"  note: break-even varied by more than 0.1 between rounds at (batch, k) = {noisy}; "
            "close other GPU programs or raise --verify_rounds")
    meta["verify_cost"] = vrows
    save_json(os.path.join(args.out, "baseline_meta.json"), meta)
    log(f"\nwrote {ar_path}, {os.path.join(args.out, 'verify_cost.csv')} (+ _rounds.csv), baseline_meta.json")


if __name__ == "__main__":
    main()
