#!/usr/bin/env python3
"""Step 3: how efficiently speculative decoding uses the GPU's parallelism.

  Part A  GPU peaks: memory bandwidth (copy), bfloat16 matrix-multiply FLOP/s, cost of one tiny GPU
          operation launched from Python, and of one GPU->CPU synchronisation. These define the roofline.
  Part B  cost of one pass, T(B, k): a forward pass over k+1 new tokens per row on a --context token KV cache
          (verify), the draft heads, and the full decoder pass as measured in real generation; for each the
          work (FLOPs) and minimum memory traffic (bytes) of the forward pass, the achieved TFLOP/s and GB/s,
          and the arithmetic intensity (FLOPs per byte), for the roofline figure. Break-even = T(k) / T(0).
  Part C  ablation of the system fixes, ms per pass: Hugging Face (DynamicCache + sdpa) -> + GQA fold ->
          + preallocated cache -> + fused heads; plain (unpadded and padded batch) and speculative (k=3).
  Part D  end-to-end sweep: prompt groups x batch 1/4/16/64 x k 0..4, each prompt generating its clean answer;
          Hugging Face plain decoding as the reference for the system gain. Prompt pass (TTFT) and generation
          timed separately; passes per row (stragglers); out-of-memory recorded.
  Part E  Amdahl breakdown: the PyTorch profiler over a whole generation, CPU and GPU time per pass split into
          draft / verify / logits / accept / bookkeeping / sync, and how busy the GPU is; Chrome traces.
  Part F  replay simulator check: passes predicted by replaying the saved acceptance traces
          (eval_heads.py) vs the passes measured live in Part D at batch 1, and vs the simple estimate from
          the average tokens per pass. Step 4 tunes the controller with this simulator.

    python hpc_bench.py                     # ~25 min -> results/hpc/
    python hpc_bench.py --parts A B C       # only some parts
    python plot_hpc.py                      # figures from results/hpc/

Writes results/hpc/: hpc.log, gpu_peaks.json, cost_table.csv, ablation.csv, sweep.csv, breakdown.csv,
simulator.csv, hpc_meta.json, traces/*.json.gz (gzip-compressed; Perfetto opens them, or gunzip first)
"""
import argparse
import csv
import json
import os
import statistics
import time
import traceback

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

import bench_baseline as bb
import fast_attention as FA
import profile_attention as PA
import spec_decode as SD

LABELS = ["draft", "verify", "logits", "accept", "bookkeeping", "sync"]


def write_csv(path, rows):
    if not rows:
        return
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


# ===================================================================== Part A
@torch.no_grad()
def gpu_peaks(device, log):
    """Measured peaks of this GPU (and the Python launch / sync costs that bound small passes)."""
    big = device.type == "cuda"
    sync = (lambda: torch.cuda.synchronize(device)) if big else (lambda: None)
    res = {}
    # memory bandwidth: device-to-device copy reads and writes every byte
    n = (256 if big else 8) * 2**20
    x = torch.ones(n, dtype=torch.float32, device=device)
    y = torch.empty_like(x)
    for _ in range(3):
        y.copy_(x)
    sync()
    t = time.perf_counter()
    reps = 20 if big else 3
    for _ in range(reps):
        y.copy_(x)
    sync()
    res["bandwidth_gbs"] = 2 * x.numel() * 4 * reps / (time.perf_counter() - t) / 1e9
    del x, y
    # bfloat16 matrix multiply
    m = 8192 if big else 512
    a = torch.randn(m, m, dtype=torch.bfloat16 if big else torch.float32, device=device)
    b = torch.randn_like(a)
    for _ in range(3):
        a @ b
    sync()
    t = time.perf_counter()
    reps = 20 if big else 3
    for _ in range(reps):
        a @ b
    sync()
    res["matmul_tflops"] = 2 * m ** 3 * reps / (time.perf_counter() - t) / 1e12
    del a, b
    # one tiny operation from Python (Python dispatch + kernel launch), and one GPU->CPU round trip
    s = torch.zeros(1, device=device)
    for _ in range(100):
        s.add_(1)
    sync()
    t = time.perf_counter()
    for _ in range(5000):
        s.add_(1)
    sync()
    res["op_launch_us"] = (time.perf_counter() - t) / 5000 * 1e6
    t = time.perf_counter()
    for _ in range(500):
        s.add_(1)
        s.item()
    res["sync_roundtrip_us"] = (time.perf_counter() - t) / 500 * 1e6 - res["op_launch_us"]
    res["ridge_flops_per_byte"] = res["matmul_tflops"] * 1e12 / (res["bandwidth_gbs"] * 1e9)
    log(f"  memory bandwidth (copy)    {res['bandwidth_gbs']:8.1f} GB/s")
    log(f"  bf16 matrix multiply       {res['matmul_tflops']:8.2f} TFLOP/s")
    log(f"  ridge point                {res['ridge_flops_per_byte']:8.1f} FLOP/byte  (below: bandwidth-bound)")
    log(f"  one tiny op from Python    {res['op_launch_us']:8.1f} us   (dispatch + launch)")
    log(f"  one GPU->CPU sync          {res['sync_roundtrip_us']:8.1f} us   (round trip)")
    return res


# ===================================================================== Part B
def pass_work(cfg, B, q, L, dtype_bytes=2):
    """FLOPs and minimum memory traffic (bytes) of one forward pass over q new tokens per row on an L-token
    context: weights read once, KV cache read once, new KV written, logits for every new token."""
    d, n_l, ff, V = cfg.hidden_size, cfg.num_hidden_layers, cfg.intermediate_size, cfg.vocab_size
    H = cfg.num_attention_heads
    Hkv = getattr(cfg, "num_key_value_heads", None) or H
    Dh = getattr(cfg, "head_dim", None) or d // H
    per_layer = d * H * Dh + 2 * d * Hkv * Dh + H * Dh * d + 3 * d * ff
    T = B * q
    flops = 2 * T * n_l * per_layer + 2 * T * d * V + n_l * 4 * T * L * H * Dh
    kv_tok = n_l * 2 * Hkv * Dh * dtype_bytes  # bytes of K and V per token, all layers
    bytes_ = (n_l * per_layer + V * d) * dtype_bytes + B * L * kv_tok + T * kv_tok + T * V * dtype_bytes
    return flops, bytes_


@torch.no_grad()
def engine_forward_ms(dec, x, mask2d, pos, C, q, reps, warmup, clock, per_row):
    """Verify forward + output layer of the decoder (SlotCache, current attention) for q new tokens on a C-token
    (possibly left-padded) context. per_row: write the cache by row positions and use a mask, as speculative
    passes do; otherwise the plain-step path (no mask when nothing is padded)."""
    device = x.device
    B = x.shape[0]
    dec.cache = SD.SlotCache(dec.n_layers, B, dec.kv_heads, dec.head_dim, C + q + 1, dec.lm.weight.dtype, device)
    pad = (mask2d[:, :C] == 0).sum(1)
    padded = bool(pad.any())
    ar = torch.arange(C + q + 1, device=device)
    col = ar[:C]
    if padded:
        m = (col[None, :, None] >= col[None, None, :]) & (col[None, None, :] >= pad[:, None, None])
        m = (m | ~m.any(-1, keepdim=True))[:, None]
    else:
        m = None
    dec.cache.set_uniform(0, C)
    dec._forward(x[:, :C], m, pos[:, :C])
    cols = C + ar[:q][None, :].expand(B, q)
    if q == 1 and not padded and not per_row:
        mask = None
    else:
        c = ar[:C + q]
        mask = ((c[None, None, :] <= cols[:, :, None]) & (c[None, None, :] >= pad[:, None, None]))[:, None]
    inp, p = x[:, C:C + q], pos[:, C:C + q]
    ts = []
    for r in range(warmup + reps):
        if per_row:
            dec.cache.set_rows(cols, C + q)
        else:
            dec.cache.set_uniform(C, C + q)
        a = clock.mark()
        h = dec._forward(inp, mask, p)
        dec.lm(h)
        b = clock.mark()
        clock.sync()
        if r >= warmup:
            ts.append(clock.ms(a, b))
    dec.cache = None
    return statistics.median(ts)


@torch.no_grad()
def draft_ms(dec, B, k, reps, clock):
    """The heads proposing k tokens for B rows: head logits, argmax, map to full-vocabulary ids."""
    device = dec.lm.weight.device
    d = dec.model.config.hidden_size
    h = torch.randn(B, d, dtype=dec.lm.weight.dtype, device=device)
    ex = [torch.randn_like(h) for _ in dec.extra_layers] or None
    ts = []
    for r in range(5 + reps):
        a = clock.mark()
        dec.vocab.to_full(dec.head_logits(h, ex, k).argmax(-1))
        b = clock.mark()
        clock.sync()
        if r >= 5:
            ts.append(clock.ms(a, b))
    return statistics.median(ts)


@torch.no_grad()
def full_pass_ms(dec, blocks, B, C, k, clock, new_tokens=24):
    """Median time of one decoder pass in a real generation (draft + verify + accept + bookkeeping + sync),
    from a C-token unpadded prompt per row."""
    prompts = [blocks[i % blocks.shape[0], :C].tolist() for i in range(B)]
    dec.generate(prompts, 6, k=k)  # warm-up
    r = dec.generate(prompts, new_tokens, k=k, clock=clock)
    steps = r.step_ms[2:] or r.step_ms
    return statistics.median(steps), float(r.tokens_per_pass.mean())


def cost_table(dec, model, blocks, batch_sizes, ks, C, reps, clock, peaks, device, log):
    rows = []
    log("  " + f"{'batch':>5} {'k':>2} {'tokens/pass':>11} {'forward ms':>10} {'draft ms':>9} {'full pass ms':>12} "
        f"{'TFLOP/s':>8} {'GB/s':>7} {'FLOP/byte':>9} {'break-even':>10}")
    base = {}
    for B in batch_sizes:
        try:
            x, mask, pos, _ = PA.make_batch(blocks, B, C, max(ks) + 1, 0.0, 0, device)
            for k in ks:
                fwd = engine_forward_ms(dec, x, mask, pos, C, k + 1, reps, 5, clock, per_row=k > 0)
                dr = draft_ms(dec, B, k, reps, clock) if k > 0 else 0.0
                full, _ = full_pass_ms(dec, blocks, B, C, k, clock)
                flops, byts = pass_work(model.config, B, k + 1, C + k + 1)
                if k == 0:
                    base[B] = full
                r = dict(batch=B, k=k, context=C, tokens_per_pass=B * (k + 1), forward_ms=round(fwd, 3),
                         draft_ms=round(dr, 3), full_pass_ms=round(full, 3), gflop=round(flops / 1e9, 2),
                         mbytes=round(byts / 1e6, 1), intensity=round(flops / byts, 2),
                         tflops=round(flops / (fwd / 1000) / 1e12, 3), gbs=round(byts / (fwd / 1000) / 1e9, 1),
                         break_even=round(full / base[B], 4))
                if peaks:
                    roof = min(peaks["matmul_tflops"] * 1e12, peaks["bandwidth_gbs"] * 1e9 * flops / byts)
                    r["roofline_tflops"] = round(roof / 1e12, 3)
                    r["pct_of_roofline"] = round(100 * flops / (fwd / 1000) / roof, 1)
                rows.append(r)
                log("  " + f"{B:>5} {k:>2} {B * (k + 1):>11} {fwd:>10.2f} {dr:>9.2f} {full:>12.2f} {r['tflops']:>8.2f} "
                    f"{r['gbs']:>7.0f} {r['intensity']:>9.1f} {r['break_even']:>10.2f}")
                bb.free_memory(device)
        except torch.cuda.OutOfMemoryError:
            bb.free_memory(device)
            log(f"  batch {B}: does not fit in GPU memory")
    return rows


# ===================================================================== Part C
@torch.no_grad()
def ablation(model, dec, blocks, batch_sizes, C, k, reps, clock, device, log, pad_frac=0.25):
    """ms per pass for each step from Hugging Face to the final system, plain and speculative."""
    unfused = SD.SpecDecoder(model, dec.heads, dec.vocab, dec.extra_layers, attn=None, fused=False)
    configs = [("hf_sdpa", "Hugging Face (DynamicCache + sdpa)", "dyn", "sdpa", False),
               ("hf_fold", "+ GQA fold (DynamicCache + sdpa_fold)", "dyn", "sdpa_fold", False),
               ("slot_sdpa", "preallocated cache only (SlotCache + sdpa)", "slot", "sdpa", False),
               ("slot_fold", "+ GQA fold + preallocated cache", "slot", "sdpa_fold", False),
               ("slot_fold_fused", "+ fused heads (final system)", "slot", "sdpa_fold", True)]
    cases = [("plain", 0, 0.0), ("plain_padded", 0, pad_frac), (f"spec_k{k}", k, 0.0)]
    rows = []
    for B in batch_sizes:
        for case, kk, pf in cases:
            if pf > 0 and B == 1:
                continue
            q = kk + 1
            try:
                x, mask, pos, padf = PA.make_batch(blocks, B, C, q, pf, 0, device)
                for key, name, cache, attn, fused in configs:
                    if fused and kk == 0:
                        continue
                    FA.use(model, attn)
                    if cache == "dyn":
                        dc, _ = bb.forward_tokens(model, x[:, :C], mask[:, :C], pos[:, :C], logits=False)
                        fwd = statistics.median(PA.time_passes(model, x, mask, pos, C, q, dc, reps, 5, clock))
                        del dc
                    else:
                        fwd = engine_forward_ms(dec, x, mask, pos, C, q, reps, 5, clock, per_row=kk > 0)
                    dr = draft_ms(dec if fused else unfused, B, kk, reps, clock) if kk > 0 else 0.0
                    rows.append(dict(config=key, description=name, batch=B, case=case, k=kk,
                                     pad_fraction=round(padf, 3), forward_ms=round(fwd, 3), draft_ms=round(dr, 3),
                                     pass_ms=round(fwd + dr, 3)))
                    bb.free_memory(device)
            except torch.cuda.OutOfMemoryError:
                bb.free_memory(device)
                log(f"  batch {B} {case}: does not fit in GPU memory")
    FA.use(model, "sdpa_fold")
    # table: one line per configuration, one column per (batch, case)
    cols = [(B, c) for B in batch_sizes for c, _, pf in cases if not (pf > 0 and B == 1)]
    log("  ms per pass (forward + draft heads); speculative column = k=%d" % k)
    log("    " + f"{'':<44}" + "".join(f"{f'b{B} {c}':>17}" for B, c in cols))
    for key, name, *_ in configs:
        cells = []
        for B, c in cols:
            r = [x for x in rows if x["config"] == key and x["batch"] == B and x["case"] == c]
            cells.append(f"{r[0]['pass_ms']:>17.2f}" if r else f"{'-':>17}")
        log("    " + f"{name:<44}" + "".join(cells))
    return rows


# ===================================================================== Part D
def group_prompts(s, max_new):
    prompts = [seq[:st + 1].tolist() for seq, st in zip(s["seqs"], s["starts"])]
    lens = [min(max(int(c), 8), max_new) for c in s["cut"]]
    return prompts, lens


def batches_for(B, n_single, n_batches, n):
    if B == 1:
        return [[i % n] for i in range(n_single)]
    return [[(j * B + i) % n for i in range(B)] for j in range(n_batches.get(B, 1))]


@torch.no_grad()
def hf_plain(model, tok, prompts, lens, clock, device):
    """Hugging Face plain decoding (sdpa + DynamicCache): a batch runs max(lens) steps, as plain decoding must."""
    ids, mask = bb.left_pad(prompts, tok.pad_token_id, device)
    _, marks, _ = bb.generate_ar(model, ids, mask, max(lens), clock)
    clock.sync()
    return clock.ms(marks[0], marks[1]), clock.ms(marks[0], marks[-1]), len(marks) - 2


def sweep(model, tok, dec, sets, groups, batch_sizes, ks, n_single, n_batches, max_new, clock, device, log):
    rows, per_row = [], {}
    for g in groups:
        prompts, lens = group_prompts(sets[g], max_new)
        too_big = False
        for B in batch_sizes:
            jobs = batches_for(B, n_single, n_batches, len(prompts))
            if too_big:
                rows.append(dict(group=g, batch=B, k="all", status="skipped"))
                continue
            # Hugging Face plain decoding: the reference for the system gain (it may run out of memory where
            # the preallocated cache still fits, which is itself a result)
            hf_ok = True
            try:
                FA.use(model, "sdpa")
                bb.generate_ar(model, *bb.left_pad([prompts[i] for i in jobs[0]], tok.pad_token_id, device), 4)
                ttft = total = 0.0
                passes = tokens = 0
                for job in jobs:
                    t1, tt, ps = hf_plain(model, tok, [prompts[i] for i in job], [lens[i] for i in job], clock, device)
                    ttft, total, passes, tokens = ttft + t1, total + tt, passes + ps, tokens + sum(lens[i] for i in job)
                rows.append(dict(group=g, batch=B, k="hf", status="ok", prompts=sum(map(len, jobs)), tokens=tokens,
                                 passes=passes, ttft_ms=round(ttft, 1), total_ms=round(total, 1),
                                 decode_ms=round(total - ttft, 1), tokens_per_pass=1.0,
                                 tok_s=round(tokens / total * 1000, 1)))
            except torch.cuda.OutOfMemoryError:
                hf_ok = False
                rows.append(dict(group=g, batch=B, k="hf", status="OOM"))
            FA.use(model, "sdpa_fold")
            bb.free_memory(device)
            # the engine, k = 0 (optimised plain decoding) .. 4
            try:
                dec.generate([prompts[i] for i in jobs[0]], 6, k=max(ks))  # warm-up
                for k in ks:
                    ttft = total = 0.0
                    passes = tokens = 0
                    row_passes, tpp, peak = [], [], 0.0
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    for job in jobs:
                        r = dec.generate([prompts[i] for i in job], [lens[i] for i in job], k=k, clock=clock)
                        ttft, total, passes = ttft + r.ttft_ms, total + r.total_ms, passes + r.steps
                        tokens += sum(r.lengths)
                        rp = (r.accepted >= 0).sum(0).tolist()
                        row_passes += rp
                        tpp += r.tokens_per_pass.tolist()
                        for i, n in zip(job, rp):
                            per_row[(g, B, k, i)] = n
                    if device.type == "cuda":
                        peak = torch.cuda.max_memory_allocated(device) / 2**30
                    mean_rp = sum(row_passes) / len(row_passes)
                    rows.append(dict(group=g, batch=B, k=k, status="ok", prompts=sum(map(len, jobs)), tokens=tokens,
                                     passes=passes, ttft_ms=round(ttft, 1), total_ms=round(total, 1),
                                     decode_ms=round(total - ttft, 1), tokens_per_pass=round(sum(tpp) / len(tpp), 3),
                                     tok_s=round(tokens / total * 1000, 1), row_passes_mean=round(mean_rp, 2),
                                     straggler=round(passes / len(jobs) / mean_rp, 3), peak_gib=round(peak, 2)))
                    bb.free_memory(device)
            except torch.cuda.OutOfMemoryError:
                bb.free_memory(device)
                too_big = True
                rows = [r for r in rows if not (r["group"] == g and r["batch"] == B and r["k"] != "hf")]
                rows.append(dict(group=g, batch=B, k="all", status="OOM"))
                log(f"  {g:<9} batch {B:>2}: does not fit in GPU memory"
                    + ("" if hf_ok else ", neither with Hugging Face") + " (recorded as OOM)")
                continue
            # summary line for this group and batch size
            sel = {r["k"]: r for r in rows if r["group"] == g and r["batch"] == B and r["status"] == "ok"}
            base = sel[0]
            cells = []
            for k in ks:
                r = sel[k]
                sp = r["tok_s"] / base["tok_s"]
                dsp = (base["decode_ms"] / base["tokens"]) / (r["decode_ms"] / r["tokens"]) if r["decode_ms"] else 0
                r.update(speedup=round(sp, 3), decode_speedup=round(dsp, 3), efficiency=round(sp / (k + 1), 3),
                         system_gain=round(base["tok_s"] / sel["hf"]["tok_s"], 3) if "hf" in sel else "",
                         prefill_share=round(base["ttft_ms"] / base["total_ms"], 3))
                cells.append(f"k{k} {sp:.2f}x")
            hf = (f"HF plain {sel['hf']['tok_s']:7.1f} tok/s -> ours plain {base['tok_s']:7.1f} "
                  f"({base['tok_s'] / sel['hf']['tok_s']:.2f}x)") if "hf" in sel else \
                f"HF plain does not fit -> ours plain {base['tok_s']:7.1f} tok/s"
            log(f"  {g:<9} batch {B:>2}: " + hf + " | speculative: " + "  ".join(cells)
                + f" | prompt pass {base['ttft_ms'] / base['total_ms']:.0%} of plain time")
    return rows, per_row


# ===================================================================== Part E
def breakdown_run(dec, prompts, lens, k, clock, device, trace_path):
    """Profile one whole generation with the decoder's labels on. Returns per-pass ms per label (CPU and GPU)."""
    dec.generate(prompts, lens, k=k)  # warm-up
    r = dec.generate(prompts, lens, k=k, clock=clock)
    wall = (r.total_ms - r.ttft_ms) / max(r.steps, 1)
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
    SD.LABELS = True
    try:
        with profile(activities=acts) as prof:
            r2 = dec.generate(prompts, lens, k=k)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
    finally:
        SD.LABELS = False
    ev = prof.events()
    if trace_path:  # a separate short generation (12 tokens per row) keeps the trace file ~10 MB
        SD.LABELS = True
        try:
            with profile(activities=acts) as tprof:
                dec.generate(prompts, [min(n, 12) for n in lens], k=k)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
        finally:
            SD.LABELS = False
        tprof.export_chrome_trace(trace_path)
    steps = max(r2.steps, 1)
    out = {"wall_ms_per_pass": wall, "passes": r2.steps, "tokens_per_pass": float(r2.tokens_per_pass.mean())}
    gpu_all = 0.0
    for L in LABELS + ["prefill"]:
        sel = [e for e in ev if e.name == L and e.device_type == DeviceType.CPU]
        out[f"{L}_cpu"] = sum(e.cpu_time_total for e in sel) / 1000 / (1 if L == "prefill" else steps)
        out[f"{L}_gpu"] = sum(e.device_time_total for e in sel) / 1000 / (1 if L == "prefill" else steps)
        if L != "prefill":
            gpu_all += out[f"{L}_gpu"]
    out["gpu_busy"] = gpu_all / wall if wall else float("nan")
    out["cpu_labelled"] = sum(out[f"{L}_cpu"] for L in LABELS)
    return out


# ===================================================================== Part F
def trace_index(s, K):
    """prompt index -> (offset, n) of its draft positions in eval_heads.py's acceptance traces: sequences are
    scored sorted by length (stable), and answers shorter than K tokens have no positions."""
    order = sorted(range(len(s["seqs"])), key=lambda i: s["seqs"][i].numel())
    idx, off = {}, 0
    for i in order:
        n = s["seqs"][i].numel() - K - int(s["starts"][i])
        if n >= 1:
            idx[i] = (off, n)
            off += n
    return idx


def replay_passes(match, k, length):
    """Greedy speculative decoding replayed on an acceptance trace match (K, n): passes needed to emit `length`
    tokens with drafts of k tokens (one token comes from the prompt pass; beyond the trace nothing is accepted)."""
    i, passes, n = 0, 0, match.shape[1]
    while i + 1 < length:
        a = 0
        if i < n:
            while a < k and match[a, i]:
                a += 1
        i += a + 1
        passes += 1
    return passes


def simulator_check(sets, traces, variant, offline, per_row, groups, ks, n_single, max_new, log):
    K = traces["K"]
    rows = []
    for g in groups:
        tr = traces["sets"].get(f"gen_{g}")
        if tr is None:
            continue
        match = tr["match"][variant]
        idx = trace_index(sets[g], K)
        _, lens = group_prompts(sets[g], max_new)
        for k in ks:
            if k == 0:
                continue
            err_r, err_u = [], []
            for i in range(n_single):
                live = per_row.get((g, 1, k, i))
                if live is None or i not in idx:
                    continue
                off, n = idx[i]
                rp = replay_passes(match[:, off:off + n], k, lens[i])
                up = (lens[i] - 1) / offline.get((g, k), 1.0)
                rows.append(dict(group=g, k=k, prompt=i, tokens=lens[i], live_passes=live, replay_passes=rp,
                                 uniform_passes=round(up, 2)))
                err_r.append((rp - live) / live)
                err_u.append((up - live) / live)
            if err_r:
                log(f"  {g:<9} k={k}: replay error {statistics.mean(err_r):+6.1%} (mean |error| "
                    f"{statistics.mean(map(abs, err_r)):5.1%}) | average-tokens-per-pass estimate "
                    f"{statistics.mean(err_u):+6.1%}  ({len(err_r)} prompts)")
    return rows


# ======================================================================= main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", default=bb.DEFAULT_MODEL_DIR)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--heads", default="runs/night1/teacher_kl_ml/final.pt")
    ap.add_argument("--traces", default="results/eval_clean/acceptance_traces.pt", help="from eval_heads.py")
    ap.add_argument("--offline_eval", default="results/eval_clean/eval.csv")
    ap.add_argument("--out", default="results/hpc")
    ap.add_argument("--parts", nargs="+", default=list("ABCDEF"), choices=list("ABCDEF"))
    ap.add_argument("--batch_sizes", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--ks", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--context", type=int, default=512, help="KV-cache length for the cost table and ablation")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--ablation_batch", type=int, nargs="+", default=[1, 16, 64])
    ap.add_argument("--ablation_k", type=int, default=3)
    ap.add_argument("--n_single", type=int, default=8, help="prompts per group at batch 1")
    ap.add_argument("--n_batches", default="4:2,16:2,64:1", help="batches per batch size, e.g. 4:2,16:2,64:1")
    ap.add_argument("--max_new", type=int, default=128)
    ap.add_argument("--breakdown", nargs="+", default=["gsm8k:1:3", "gsm8k:16:3", "wikitext:64:2"],
                    help="group:batch:k configurations for the Amdahl breakdown")
    ap.add_argument("--mem_cap_gib", type=float, default=None)
    ap.add_argument("--mem_reserve_gib", type=float, default=0.5)
    args = ap.parse_args(argv)
    os.makedirs(os.path.join(args.out, "traces"), exist_ok=True)
    try:
        _main(args)
    except SystemExit:
        raise
    except BaseException as e:
        with open(os.path.join(args.out, "hpc.log"), "a") as fh:
            what = ("OUT OF GPU MEMORY" if isinstance(e, torch.cuda.OutOfMemoryError) else
                    "INTERRUPTED (Ctrl+C)" if isinstance(e, KeyboardInterrupt) else "ERROR")
            fh.write(f"\n{what} ({type(e).__name__}):\n" + traceback.format_exc())
        raise


def _main(args):
    if os.path.exists(os.path.join(args.out, "hpc.log")):
        os.remove(os.path.join(args.out, "hpc.log"))
    log = bb.Logger(os.path.join(args.out, "hpc.log"))
    device = bb.pick_device()
    clock = bb.Clock(device)
    hw = bb.hardware_info(device)
    hw["memory"] = bb.cap_gpu_memory(device, args.mem_cap_gib, args.mem_reserve_gib)
    log(f"===== {bb.now()}  hpc_bench.py  parts {' '.join(args.parts)}  heads={args.heads}\nhardware: {hw}")
    meta = {"created": bb.now(), "hardware": hw, "base_model": bb.model_meta(args.model_dir), "args": vars(args)}
    n_batches = {int(a): int(b) for a, b in (x.split(":") for x in args.n_batches.split(","))}
    sets = torch.load(os.path.join(args.data_dir, "eval_sets.pt"), weights_only=False)["sets"]
    groups = list(sets)
    blocks = bb.read_blocks(os.path.join(args.data_dir, "val.bin"), args.context + 8 + max(args.ks) + 1,
                            max(args.batch_sizes + args.ablation_batch))
    peaks = None
    if os.path.exists(os.path.join(args.out, "gpu_peaks.json")):  # from an earlier run of Part A
        with open(os.path.join(args.out, "gpu_peaks.json")) as fh:
            peaks = json.load(fh)

    if "A" in args.parts:
        log("\nPart A: GPU peaks")
        peaks = gpu_peaks(device, log)
        bb.save_json(os.path.join(args.out, "gpu_peaks.json"), peaks)
        meta["peaks"] = peaks
        bb.free_memory(device)

    model, tok = bb.load_base(args.model_dir, torch.bfloat16, device)
    dec = SD.load_decoder(model, args.heads)  # SlotCache + sdpa_fold + fused heads: the final system
    variant = os.path.basename(os.path.dirname(args.heads))
    meta["heads_info"] = dict(variant=variant, num_heads=dec.heads.num_heads, head_vocab=dec.vocab.size,
                              extra_layers=dec.extra_layers, fused=dec.fused)

    if "B" in args.parts:
        log(f"\nPart B: cost of one pass at a {args.context}-token context (median of {args.reps}); forward = verify "
            "pass + output layer; full pass = measured inside generation (draft + verify + accept + bookkeeping + "
            "sync); TFLOP/s, GB/s and FLOP/byte are for the forward pass")
        rows = cost_table(dec, model, blocks, args.batch_sizes, args.ks, args.context, args.reps, clock, peaks, device,
                          log)
        write_csv(os.path.join(args.out, "cost_table.csv"), rows)
        meta["cost_table"] = rows

    if "C" in args.parts:
        log(f"\nPart C: ablation of the system fixes at a {args.context}-token context")
        rows = ablation(model, dec, blocks, args.ablation_batch, args.context, args.ablation_k, args.reps, clock,
                        device, log)
        write_csv(os.path.join(args.out, "ablation.csv"), rows)
        meta["ablation"] = rows

    per_row = {}
    if "D" in args.parts:
        log(f"\nPart D: end-to-end, greedy, each prompt generates its clean answer (8..{args.max_new} tokens); "
            f"batch 1 = {args.n_single} prompts one at a time, batches per size {n_batches}")
        rows, per_row = sweep(model, tok, dec, sets, groups, args.batch_sizes, args.ks, args.n_single, n_batches,
                              args.max_new, clock, device, log)
        write_csv(os.path.join(args.out, "sweep.csv"), rows)
        meta["sweep"] = rows
        log("\n  best k per group and batch size (end-to-end speedup over our plain decoding; parallel efficiency "
            "= speedup / (k+1)):")
        for g in groups:
            for B in args.batch_sizes:
                rr = [r for r in rows if r["group"] == g and r["batch"] == B and r.get("speedup")]
                if rr:
                    best = max(rr, key=lambda r: r["speedup"])
                    log(f"    {g:<9} batch {B:>2}: k={best['k']} {best['speedup']:.2f}x (generation only "
                        f"{best['decode_speedup']:.2f}x), efficiency {best['efficiency']:.0%}, straggler factor "
                        f"{best['straggler']:.2f}")

    if "E" in args.parts:
        log("\nPart E: where the time of one pass goes (PyTorch profiler over a whole generation, ms per pass)")
        rows = []
        log("    " + f"{'configuration':<20}" + "".join(f"{L:>12}" for L in LABELS) + f"{'wall':>8}{'GPU busy':>9}")
        for i, spec in enumerate(args.breakdown):
            g, B, k = spec.split(":")
            B, k = int(B), int(k)
            if g not in sets:
                continue
            prompts, lens = group_prompts(sets[g], args.max_new)
            job = [j % len(prompts) for j in range(B)]
            tr = os.path.join(args.out, "traces", f"{g}_b{B}_k{k}.json.gz") if i < 2 else None
            try:
                bd = breakdown_run(dec, [prompts[j] for j in job], [lens[j] for j in job], k, clock, device, tr)
            except torch.cuda.OutOfMemoryError:
                bb.free_memory(device)
                log(f"    {spec}: does not fit in GPU memory")
                continue
            bd.update(group=g, batch=B, k=k)
            rows.append(bd)
            log("    " + f"{spec + ' cpu':<20}" + "".join(f"{bd[L + '_cpu']:>12.2f}" for L in LABELS)
                + f"{bd['wall_ms_per_pass']:>8.2f}")
            log("    " + f"{spec + ' gpu':<20}" + "".join(f"{bd[L + '_gpu']:>12.2f}" for L in LABELS)
                + f"{'':>8}{bd['gpu_busy']:>9.0%}")
            bb.free_memory(device)
        log("  cpu = Python + launching (time on the CPU inside each part); gpu = kernel time those parts caused;")
        log("  GPU busy well below 100% means the pass is limited by the CPU, not the GPU")
        write_csv(os.path.join(args.out, "breakdown.csv"), rows)
        meta["breakdown"] = rows

    if "F" in args.parts:
        log("\nPart F: replay simulator vs live decoding (batch-1 prompts from Part D)")
        if not per_row:
            log("  needs Part D in the same run")
        elif not os.path.exists(args.traces):
            log(f"  {args.traces} not found (run eval_heads.py)")
        else:
            traces = torch.load(args.traces, weights_only=False)
            offline = {}
            if os.path.exists(args.offline_eval):
                with open(args.offline_eval) as fh:
                    for r in csv.DictReader(fh):
                        if r["variant"] == variant and r["set"].startswith("gen_"):
                            for k in args.ks:
                                if f"tps_{k}" in r:
                                    offline[(r["set"][4:], k)] = float(r[f"tps_{k}"])
            if variant not in traces["variants"]:
                log(f"  traces have no variant {variant}")
            else:
                rows = simulator_check(sets, traces, variant, offline, per_row, groups, args.ks, args.n_single,
                                       args.max_new, log)
                write_csv(os.path.join(args.out, "simulator.csv"), rows)
                meta["simulator"] = rows
    bb.save_json(os.path.join(args.out, "hpc_meta.json"), meta)
    log(f"\nwrote {args.out}/ (then: python plot_hpc.py)")


if __name__ == "__main__":
    main()
