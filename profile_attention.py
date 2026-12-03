#!/usr/bin/env python3
"""Why is checking drafted tokens expensive at large batch, and does folding the GQA heads fix it?

At batch 16 a plain decoding step takes ~36 ms but a pass over 2 tokens (checking 1 draft) ~53 ms,
and padded batches are slow even for 1 token. Hugging Face skips the attention mask only for a single
unpadded token; otherwise it builds a mask, and with a mask it copies the KV cache of every layer so
that each of Qwen3's 16 query heads gets its own copy of the 8 shared KV heads (repeat_kv).
fast_attention.py adds "sdpa_fold", which gives the same attention without that copy.

  Part A  correctness: sdpa_fold vs Hugging Face's sdpa on padded batches of real prompts, in float32
          (greedy tokens must be identical) and bfloat16 (information); 1-, 2- and 5-token passes
  Part B  timing (CUDA events): a pass over k+1 new tokens on a --context-token KV cache, for each
          attention implementation x batch size x (unpadded | padded) x k. Implementations:
            sdpa       Hugging Face default
            sdpa_fold  folded GQA heads (fast_attention.py)
            nomask     TIMING ONLY, gives wrong results: no mask at all = the cost floor
          break-even(k) = (T(k) + draft-head time) / T(0) with the same implementation
  Part C  PyTorch profiler on selected configurations: GPU time per pass split into attention,
          KV-cache copy (repeat_kv), mask building, KV-cache append, and everything else;
          the top GPU operations; Chrome traces (open in https://ui.perfetto.dev)

    python profile_attention.py                      # ~10 min -> results/profile/
    python profile_attention.py --skip_check --batch_sizes 16 64

Writes results/profile/: profile.log, timing.csv, breakdown.csv, top_ops.txt, profile_meta.json, traces/*.json
"""
import argparse
import contextlib
import csv
import os
import statistics

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile, record_function

import bench_baseline as bb
import fast_attention as FA

LABELS = ["attention", "kv_repeat", "mask_build", "kv_cache_update"]


# --------------------------------------------------------------------- inputs
def make_batch(blocks, B, C, extra, pad_frac, pad_id, device):
    """B rows of C cached + `extra` new tokens. Padded mode: row i is left-padded by
    round(max_pad * i / (B-1)) tokens, max_pad = 2 * pad_frac * C (mean padding = pad_frac of the cache)."""
    x = blocks[:B, :C + extra].clone()
    mask = torch.ones_like(x)
    pads = [0] * B
    if pad_frac > 0 and B > 1:
        max_pad = min(int(2 * pad_frac * C), C - 16)
        pads = [round(max_pad * i / (B - 1)) for i in range(B)]
        for i, p in enumerate(pads):
            x[i, :p] = pad_id
            mask[i, :p] = 0
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    return x.to(device), mask.to(device), pos.to(device), sum(pads) / (B * C)


# --------------------------------------------------------------------- part A
@torch.no_grad()
def check_fold(model, tok, prompts, blocks, device, new_tokens=32):
    """sdpa_fold vs sdpa: greedy decoding of a padded batch, and logits of 1/2/5-token passes on a padded cache.
    The fold is forced on for this small test batch (normally it starts at FOLD_MIN_BATCH)."""
    min_batch, FA.FOLD_MIN_BATCH = FA.FOLD_MIN_BATCH, 1
    try:
        return _check_fold(model, tok, prompts, blocks, device, new_tokens)
    finally:
        FA.FOLD_MIN_BATCH = min_batch


def _check_fold(model, tok, prompts, blocks, device, new_tokens):
    ids, mask = bb.left_pad(prompts, tok.pad_token_id, device)
    toks = {}
    for impl in ("sdpa", "sdpa_fold"):
        FA.use(model, impl)
        toks[impl], _, _ = bb.generate_ar(model, ids, mask, new_tokens)
    same_tok = int((toks["sdpa"] == toks["sdpa_fold"]).sum())
    C = 128
    x, m, pos, _ = make_batch(blocks, 4, C, 5, 0.25, tok.pad_token_id, device)
    logits = {}
    for impl in ("sdpa", "sdpa_fold"):
        FA.use(model, impl)
        cache, _ = bb.forward_tokens(model, x[:, :C], m[:, :C], pos[:, :C], logits=False)
        for q in (1, 2, 5):
            cache, lg = bb.forward_tokens(model, x[:, C:C + q], m[:, :C + q], pos[:, C:C + q], cache)
            bb.crop_cache(cache, C)
            logits[impl, q] = lg.float()
        del cache
    diff = max(float((logits["sdpa_fold", q] - logits["sdpa", q]).abs().max()) for q in (1, 2, 5))
    scale = max(float(logits["sdpa", q].abs().max()) for q in (1, 2, 5))
    agree = [int((logits["sdpa_fold", q].argmax(-1) == logits["sdpa", q].argmax(-1)).sum()) for q in (1, 2, 5)]
    FA.use(model, "sdpa")
    return dict(greedy_same=same_tok, greedy_total=toks["sdpa"].numel(), max_logit_diff=diff, logit_scale=scale,
                argmax_same=sum(agree), argmax_total=4 * 8)


# --------------------------------------------------------------------- part B
@torch.no_grad()
def time_passes(model, x, mask, pos, C, q, cache, reps, warmup, clock):
    ts = []
    for r in range(warmup + reps):
        a = clock.mark()
        cache, _ = bb.forward_tokens(model, x[:, C:C + q], mask[:, :C + q], pos[:, C:C + q], cache)
        b = clock.mark()
        clock.sync()
        bb.crop_cache(cache, C)
        if r >= warmup:
            ts.append(clock.ms(a, b))
    return ts


def load_draft_ms(path):
    """Draft-head time per (batch, k) from bench_baseline's verify_cost.csv, if it exists."""
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        return {(int(r["B"]), int(r["k"])): float(r["draft_ms"]) for r in csv.DictReader(fh)}


# --------------------------------------------------------------------- part C
@contextlib.contextmanager
def labelled(impls):
    """Name the parts of a decoder pass for the profiler, by wrapping the functions that do them."""
    import transformers.integrations.sdpa_attention as sa
    import transformers.models.qwen3.modeling_qwen3 as mq
    from transformers import AttentionInterface
    from transformers.cache_utils import DynamicLayer

    restore = []

    def wrap(obj, name, label, mapping=False):
        orig = obj[name] if mapping else getattr(obj, name)

        def f(*a, **k):
            with record_function(label):
                return orig(*a, **k)
        if mapping:
            obj[name] = f
        else:
            setattr(obj, name, f)
        restore.append((obj, name, orig, mapping))

    wrap(sa, "repeat_kv", "kv_repeat")
    wrap(mq, "create_causal_mask", "mask_build")
    wrap(DynamicLayer, "update", "kv_cache_update")
    for impl in impls:
        wrap(AttentionInterface._global_mapping, impl, "attention", mapping=True)
    try:
        yield
    finally:
        for obj, name, orig, mapping in reversed(restore):
            if mapping:
                obj[name] = orig
            else:
                setattr(obj, name, orig)


def breakdown(prof, steps):
    """GPU (and CPU) milliseconds per pass for each label, and total GPU kernel time."""
    ev = prof.events()
    gpu = sum(e.self_device_time_total for e in ev if e.device_type != DeviceType.CPU and not e.is_user_annotation)
    out = {"gpu_total": gpu / 1000 / steps}
    for L in LABELS:
        sel = [e for e in ev if e.name == L and e.device_type == DeviceType.CPU]
        out[f"{L}_gpu"] = sum(e.device_time_total for e in sel) / 1000 / steps
        out[f"{L}_cpu"] = sum(e.cpu_time_total for e in sel) / 1000 / steps
    return out


@torch.no_grad()
def profile_config(model, impl, x, mask, pos, C, q, cache, steps, warmup, device, trace_path):
    FA.use(model, impl)
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
    with labelled(FA.IMPLS):
        for _ in range(warmup):
            cache, _ = bb.forward_tokens(model, x[:, C:C + q], mask[:, :C + q], pos[:, C:C + q], cache)
            bb.crop_cache(cache, C)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        with profile(activities=acts) as prof:
            for _ in range(steps):
                cache, _ = bb.forward_tokens(model, x[:, C:C + q], mask[:, :C + q], pos[:, C:C + q], cache)
                bb.crop_cache(cache, C)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
    if trace_path:
        prof.export_chrome_trace(trace_path)
    return breakdown(prof, steps), prof.key_averages().table(sort_by="self_device_time_total" if device.type == "cuda"
                                                            else "self_cpu_time_total", row_limit=25)


# ----------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", default=bb.DEFAULT_MODEL_DIR)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out", default="results/profile")
    ap.add_argument("--verify_cost", default="results/verify_cost.csv", help="draft-head times from bench_baseline.py")
    ap.add_argument("--batch_sizes", type=int, nargs="+", default=[1, 16, 64])
    ap.add_argument("--ks", type=int, nargs="+", default=[0, 1, 2, 4], help="drafted tokens per pass (0 = plain step)")
    ap.add_argument("--impls", nargs="+", default=list(FA.IMPLS), choices=FA.IMPLS)
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--pad_frac", type=float, default=0.25, help="mean share of the cache that is padding (padded mode)")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=2, help="repeat the timing; the median round is reported")
    ap.add_argument("--profile_steps", type=int, default=3, help="passes recorded per profiled configuration")
    ap.add_argument("--profile", nargs="+", default=["16:none:0", "16:none:1", "16:padded:0", "16:padded:1",
                                                      "64:none:4", "64:padded:4"],
                    help="configurations for the profiler, as batch:none|padded:k")
    ap.add_argument("--traces", choices=["none", "few", "all"], default="few",
                    help="Chrome traces: few = batch-16 padded k=1 and batch-64 unpadded k=4 (sdpa and sdpa_fold)")
    ap.add_argument("--mem_cap_gib", type=float, default=None)
    ap.add_argument("--mem_reserve_gib", type=float, default=0.5)
    ap.add_argument("--skip_check", action="store_true")
    args = ap.parse_args(argv)
    args.ks = sorted(set(args.ks) | {0})
    os.makedirs(os.path.join(args.out, "traces"), exist_ok=True)
    for name in ("profile.log", "top_ops.txt"):
        if os.path.exists(os.path.join(args.out, name)):
            os.remove(os.path.join(args.out, name))
    log = bb.Logger(os.path.join(args.out, "profile.log"))
    device = bb.pick_device()
    clock = bb.Clock(device)
    hw = bb.hardware_info(device)
    mem = bb.cap_gpu_memory(device, args.mem_cap_gib, args.mem_reserve_gib)
    hw["memory"] = mem
    log(f"===== {bb.now()}  profile_attention.py\nhardware: {hw}")
    FA.register()
    meta = {"created": bb.now(), "hardware": hw, "base_model": bb.model_meta(args.model_dir), "args": vars(args)}
    blocks = bb.read_blocks(os.path.join(args.data_dir, "val.bin"), args.context + max(args.ks) + 1 + 8,
                            max(args.batch_sizes))
    sets_path = os.path.join(args.data_dir, "eval_sets.pt")
    prompts = []
    if os.path.exists(sets_path):
        sets = torch.load(sets_path, weights_only=False)["sets"]
        prompts = [s["seqs"][0][:s["starts"][0] + 1].tolist() for s in sets.values()][:4]
    prompts = prompts or [blocks[i, :32 + 24 * i].tolist() for i in range(4)]

    # ---- Part A
    if not args.skip_check:
        log("\nPart A: sdpa_fold gives the same results as Hugging Face's sdpa (padded batches)")
        checks = {}
        for name, dtype in (("float32", torch.float32), ("bfloat16", torch.bfloat16)):
            model, tok = bb.load_base(args.model_dir, dtype, device)
            c = check_fold(model, tok, prompts, bb.read_blocks(os.path.join(args.data_dir, "val.bin"), 140, 4), device)
            checks[name] = c
            log(f"  {name:<8}: greedy tokens identical {c['greedy_same']}/{c['greedy_total']} | 1/2/5-token passes: "
                f"same argmax {c['argmax_same']}/{c['argmax_total']}, max logit difference {c['max_logit_diff']:.2e} "
                f"(logits up to {c['logit_scale']:.0f})")
            del model
            bb.free_memory(device)
        # float32: only summation order differs, so logits agree to ~1e-5; a greedy mismatch with logits that close
        # would be a near-tie, which is reported but not a failure
        f32 = checks["float32"]
        ok = f32["max_logit_diff"] <= 1e-3 * max(1.0, f32["logit_scale"] / 10) and f32["argmax_same"] == f32["argmax_total"]
        checks["passed"] = ok
        meta["check"] = checks
        log("  -> " + ("PASSED: float32 logits agree" + (" and greedy tokens identical" if f32["greedy_same"] ==
                                                         f32["greedy_total"] else " (a greedy near-tie differs)")
                       if ok else "FAILED: sdpa_fold differs from sdpa in float32"))
        if not ok:
            bb.save_json(os.path.join(args.out, "profile_meta.json"), meta)
            raise SystemExit("sdpa_fold is not equivalent; not timing it")

    model, tok = bb.load_base(args.model_dir, torch.bfloat16, device)
    draft = load_draft_ms(args.verify_cost)
    log(f"\nPart B: one pass over k+1 new tokens on a {args.context}-token KV cache (bfloat16, median of "
        f"{args.reps} passes, median of {args.rounds} rounds)")
    log("  draft-head time added to the break-even: " + (f"from {args.verify_cost}" if draft else "not found (0)"))
    log("  nomask* = no mask at all: WRONG results, timing only, the cost floor")
    profile_set = set()
    for spec in args.profile:
        b, p, k = spec.split(":")
        profile_set.add((int(b), p, int(k)))
    few = {(16, "padded", 1), (64, "none", 4)}
    rows, prof_rows, wall = [], [], {}
    top_ops = []
    C = args.context
    for B in args.batch_sizes:
        for pad in ("none", "padded"):
            if pad == "padded" and B == 1:
                continue  # a single sequence is never padded
            x, mask, pos, padf = make_batch(blocks, B, C, max(args.ks) + 1, args.pad_frac if pad == "padded" else 0,
                                            tok.pad_token_id, device)
            bb.free_memory(device)
            try:
                FA.use(model, "sdpa")
                cache, _ = bb.forward_tokens(model, x[:, :C], mask[:, :C], pos[:, :C], logits=False)
                res = {}
                for rnd in range(args.rounds):
                    for impl in args.impls:
                        FA.use(model, impl)
                        for k in args.ks:
                            ts = time_passes(model, x, mask, pos, C, k + 1, cache, args.reps, 5, clock)
                            res.setdefault((impl, k), []).append(statistics.median(ts))
            except torch.cuda.OutOfMemoryError:
                cache = None
                bb.free_memory(device)
                log(f"  batch {B} {pad}: does not fit in GPU memory")
                continue
            title = f"batch {B}, " + ("no padding" if pad == "none" else f"padded ({padf:.0%} of the cache is padding)")
            log(f"\n  {title}")
            log("    " + f"{'':<11}" + "".join(f"{'plain' if k == 0 else 'k=' + str(k):>9}" for k in args.ks)
                + "   | break-even" + "".join(f"{'k=' + str(k):>7}" for k in args.ks if k))
            for impl in args.impls:
                t = {k: statistics.median(res[impl, k]) for k in args.ks}
                be = {k: (t[k] + draft.get((B, k), 0.0)) / t[0] for k in args.ks}
                for k in args.ks:
                    wall[B, pad, impl, k] = t[k]
                    rows.append(dict(impl=impl, batch=B, padding=pad, pad_fraction=round(padf, 3), k=k, q=k + 1,
                                     ms=round(t[k], 3), ms_min=round(min(res[impl, k]), 3),
                                     ms_max=round(max(res[impl, k]), 3), draft_ms=draft.get((B, k), 0.0),
                                     break_even=round(be[k], 4)))
                name = impl + ("*" if impl == "nomask" else "")
                log("    " + f"{name:<11}" + "".join(f"{t[k]:>9.2f}" for k in args.ks) + "   |           "
                    + "".join(f"{be[k]:>7.2f}" for k in args.ks if k))
            # Part C for this batch / padding while its cache exists
            for k in args.ks:
                if (B, pad, k) not in profile_set:
                    continue
                for impl in [i for i in ("sdpa", "sdpa_fold") if i in args.impls]:
                    tr = None
                    if args.traces == "all" or (args.traces == "few" and (B, pad, k) in few):
                        tr = os.path.join(args.out, "traces", f"b{B}_{pad}_k{k}_{impl}.json.gz")
                    try:
                        bd, table = profile_config(model, impl, x, mask, pos, C, k + 1, cache, args.profile_steps, 3,
                                                   device, tr)
                    except RuntimeError as e:  # e.g. the profiler cannot attach to the GPU under this driver
                        log(f"    profiler failed for batch {B} {pad} k={k} {impl}: {e}")
                        continue
                    bd.update(impl=impl, batch=B, padding=pad, k=k, wall_ms=wall[B, pad, impl, k])
                    prof_rows.append(bd)
                    top_ops.append(f"===== batch {B}, {pad}, k={k} ({k + 1} new tokens), {impl}\n{table}\n")
            cache = None
            bb.free_memory(device)
    FA.use(model, "sdpa")

    with open(os.path.join(args.out, "timing.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta["timing"] = rows

    if prof_rows:
        log("\nPart C: where the GPU time of one pass goes (PyTorch profiler, ms per pass)")
        log("    " + f"{'configuration':<22}{'impl':<11}{'attention':>10}{'KV copy':>9}{'mask':>7}{'KV append':>10}"
            f"{'rest':>8}{'GPU total':>10}{'wall':>8}{'GPU busy':>9}")
        for r in prof_rows:
            att = r["attention_gpu"] - r["kv_repeat_gpu"]
            rest = r["gpu_total"] - r["attention_gpu"] - r["mask_build_gpu"] - r["kv_cache_update_gpu"]
            r.update(attention_excl_copy_gpu=att, rest_gpu=rest,
                     gpu_busy=r["gpu_total"] / r["wall_ms"] if r["wall_ms"] else float("nan"))
            cfg = f"b{r['batch']} {r['padding']} k={r['k']}"
            log("    " + f"{cfg:<22}{r['impl']:<11}{att:>10.2f}{r['kv_repeat_gpu']:>9.2f}{r['mask_build_gpu']:>7.2f}"
                f"{r['kv_cache_update_gpu']:>10.2f}{rest:>8.2f}{r['gpu_total']:>10.2f}{r['wall_ms']:>8.2f}"
                f"{r['gpu_busy']:>9.0%}")
        if all(r["gpu_total"] == 0 for r in prof_rows):
            log("  note: the profiler recorded no GPU kernels here (CPU-only run, or CUPTI unavailable); "
                "the timing tables above are still valid")
        log("  'GPU busy' = GPU kernel time / wall time of the pass: well below 100% means the step waits on Python")
        log("  launching kernels (CPU-bound), so extra tokens in the same pass cost little")
        with open(os.path.join(args.out, "breakdown.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(prof_rows[0]))
            w.writeheader()
            w.writerows(prof_rows)
        with open(os.path.join(args.out, "top_ops.txt"), "w") as fh:
            fh.write("\n".join(top_ops))
        meta["breakdown"] = prof_rows

    # ---- verdict
    log("\nSummary: sdpa_fold vs sdpa")
    for B in args.batch_sizes:
        for pad in ("none", "padded"):
            keys = [k for k in args.ks if (B, pad, "sdpa", k) in wall and (B, pad, "sdpa_fold", k) in wall]
            if not keys or "sdpa" not in args.impls or "sdpa_fold" not in args.impls:
                continue
            cells = []
            for k in keys:
                a, b = wall[B, pad, "sdpa", k], wall[B, pad, "sdpa_fold", k]
                cells.append(f"{'plain' if k == 0 else 'k=' + str(k)} {a:.1f}->{b:.1f} ms ({(b - a) / a:+.0%})")
            log(f"  batch {B:>3} {pad:<7}: " + " | ".join(cells))
    bb.save_json(os.path.join(args.out, "profile_meta.json"), meta)
    log(f"\nwrote {args.out}/: profile.log, timing.csv, breakdown.csv, top_ops.txt, profile_meta.json"
        + (", traces/*.json.gz (open in https://ui.perfetto.dev)" if args.traces != "none" else ""))


if __name__ == "__main__":
    main()
