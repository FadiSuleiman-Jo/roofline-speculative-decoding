#!/usr/bin/env python3
"""Step 4a: tune the draft-length controller offline, by replaying acceptance traces with the measured costs.

The replay simulator (validated in step 3, Part F: -1% to +4% error on passes) decodes every prompt from its
acceptance trace (eval_heads.py: which heads were right at every answer position) and charges each pass its
measured cost T(B, k) from hpc_bench.py's cost table. Any controller from controller.py runs through it
unchanged, choosing k before every pass and observing the accepted counts after it.

  Part 0  (GPU, ~1 min) measure what a plain pass costs once a batch's rows differ in length (the per-row path),
          for every batch size; the cost model needs it (skip with --no_measure: then estimated)
  Part 1  tuning on prompts --tune_from and later (the live benchmark uses only earlier prompts, so the live
          test is held out): every fixed k, the acceptance-only rule, the adaptive controller untuned and over a
          grid of settings; per prompt group x batch size, decoding speedup over plain decoding
  Part 2  choose the adaptive settings (best geometric-mean fraction of the oracle, never more than 2% slower
          than plain decoding in any group x batch size) and the lookup tables (best fixed k per batch size, and
          per prompt group and batch size); write controller_config.json
  Part 3  predictions for the live benchmark's prompts, to compare with what bench_controller.py measures

    python sim_controller.py                # ~3 min -> results/controller/
    python bench_controller.py              # then the live comparison

Writes results/controller/: controller_config.json, sim.csv, sim_predictions.csv, sim.log
"""
import argparse
import itertools
import json
import math
import os
import statistics
import time

import torch

import controller as C
import hpc_bench as HB

DEFAULT_GRID = dict(z=[0.0, 0.5, 1.0, 2.0], margin=[0.0, 0.03, 0.08], probe_every=[0, 8, 24], decay=[0.9, 1.0],
                    prior_strength=[2.0, 8.0])
METHODS = ["fixed_0", "fixed_1", "fixed_2", "fixed_3", "fixed_4", "accept_only", "lookup_batch", "lookup_group",
           "adaptive_untuned", "adaptive"]


# ------------------------------------------------------------------ traces
def group_rows(sets, traces, variant, g, max_new):
    """{prompt index: (acc, L)}: acc[p] = leading heads right at answer position p (0..K), L = tokens to generate."""
    K = traces["K"]
    match = traces["sets"][f"gen_{g}"]["match"][variant]
    idx = HB.trace_index(sets[g], K)
    _, lens = HB.group_prompts(sets[g], max_new)
    out = {}
    for i, (off, n) in idx.items():
        acc = match[:, off:off + n].int().cumprod(0).sum(0).tolist()
        out[i] = (acc, lens[i])
    return out


def prior_from(rows_by_group, K):
    """Pooled conditional acceptance of heads 1..K over all tuning positions (group-agnostic prior)."""
    att, suc = [0] * K, [0] * K
    for rows in rows_by_group.values():
        for acc, _ in rows:
            for a in acc:
                for j in range(K):
                    if a >= j:
                        att[j] += 1
                        suc[j] += a >= j + 1
    return [round(s / max(n, 1), 4) for s, n in zip(suc, att)]


# --------------------------------------------------------------- simulator
def simulate(ctrl, batch, B, cost):
    """Replay one batch: batch = [(acc, L), ...]. Returns (decode ms, passes, sum of k over passes)."""
    n = len(batch)
    acc = [r[0] for r in batch]
    L = [r[1] for r in batch]
    pos, tok = [0] * n, [1] * n
    live = [L[b] > 1 for b in range(n)]
    n_live = sum(live)
    ctrl.reset(B, L)
    ms, passes, ksum, diverged = 0.0, 0, 0, False
    while n_live:
        k = ctrl.choose(passes, B)
        hist = [0] * (k + 1)
        for b in range(n):
            if not live[b]:
                continue
            p, al = pos[b], acc[b]
            a = al[p] if p < len(al) else 0
            if a > k:
                a = k
            hist[a] += 1
            pos[b] = p + a + 1
            tok[b] += a + 1
            if tok[b] >= L[b]:
                live[b] = False
                n_live -= 1
        ms += cost.ms(B, k, diverged)
        if k > 0 and B > 1:
            diverged = True
        passes += 1
        ksum += k
        ctrl.observe(k, hist if (k > 0 or diverged) else None)
    return ms, passes, ksum


def batches_of(rows, B):
    keys = sorted(rows)
    if B == 1:
        return [[rows[i]] for i in keys]
    return [[rows[i] for i in keys[j:j + B]] for j in range(0, len(keys) - B + 1, B)]


def evaluate(make_ctrl, cells, cost):
    """cells: {(group, B): [batch, ...]} -> {(group, B): (ms, passes, mean k)}"""
    res = {}
    for (g, B), batches in cells.items():
        ms = passes = ksum = 0
        for bt in batches:
            m, p, ks = simulate(make_ctrl(g), bt, B, cost)
            ms, passes, ksum = ms + m, passes + p, ksum + ks
        res[(g, B)] = (ms, passes, ksum / max(passes, 1))
    return res


def geomean(xs):
    xs = [x for x in xs if x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


# ------------------------------------------------------------ measurement
class _Script(C.Controller):
    name = "script"

    def __init__(self, ks, max_k):
        super().__init__()
        self.ks, self.max_k = ks, max_k

    def choose(self, step, batch, ctx=None):
        return self.ks[min(step, len(self.ks) - 1)]


@torch.no_grad()
def measure_plain_after_divergence(args, batch_sizes, log):
    """ms of a plain pass once rows differ in length: one k=1 pass, then plain passes (median after the first 3)."""
    import bench_baseline as bb
    import spec_decode as SD

    device = bb.pick_device()
    clock = bb.Clock(device)
    bb.cap_gpu_memory(device, None, 0.5)
    model, _ = bb.load_base(args.model_dir, torch.bfloat16, device)
    dec = SD.load_decoder(model, args.heads)
    blocks = bb.read_blocks(os.path.join(args.data_dir, "val.bin"), args.context, max(batch_sizes))
    out = {}
    for B in batch_sizes:
        if B == 1:
            continue  # a single row never diverges: it keeps the cheap plain path
        prompts = [blocks[i % blocks.shape[0]].tolist() for i in range(B)]
        try:
            dec.generate(prompts, 6, controller=_Script([1] + [0] * 40, 1))  # warm-up
            r = dec.generate(prompts, 28, controller=_Script([1] + [0] * 40, 1), clock=clock)
        except torch.cuda.OutOfMemoryError:
            bb.free_memory(device)
            continue
        out[B] = statistics.median(r.step_ms[3:])
        log(f"  batch {B:>2}: plain pass after divergence {out[B]:6.2f} ms")
        bb.free_memory(device)
    del model, dec
    bb.free_memory(device)
    return out


# ------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--traces", default="results/eval_clean/acceptance_traces.pt")
    ap.add_argument("--cost", default="results/hpc/cost_table.csv")
    ap.add_argument("--variant", default="teacher_kl_ml")
    ap.add_argument("--model_dir", default=HB.bb.DEFAULT_MODEL_DIR)
    ap.add_argument("--heads", default="runs/night1/teacher_kl_ml/final.pt")
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--out", default="results/controller")
    ap.add_argument("--batch_sizes", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--tune_from", type=int, default=64, help="tune on prompts with this index and later")
    ap.add_argument("--max_new", type=int, default=128)
    ap.add_argument("--max_regression", type=float, default=0.98,
                    help="adaptive settings must reach at least this speedup over plain decoding in every cell")
    ap.add_argument("--n_single", type=int, default=16, help="live benchmark: prompts per group at batch 1")
    ap.add_argument("--n_batches", default="4:4,16:2,64:1", help="live benchmark: batches per batch size")
    ap.add_argument("--no_measure", action="store_true", help="skip Part 0 (estimate the plain-after-divergence cost)")
    ap.add_argument("--grid", default=None, help="JSON with lists for z, margin, probe_every, decay, prior_strength")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "sim.log")
    if os.path.exists(log_path):
        os.remove(log_path)
    log = HB.bb.Logger(log_path)
    log(f"===== {HB.bb.now()}  sim_controller.py  traces={args.traces} cost={args.cost}")
    t0 = time.time()

    # ---- Part 0
    diverged = None
    if not args.no_measure:
        log("\nPart 0: cost of a plain pass after the rows of a batch diverge (per-row path), "
            f"{args.context}-token context")
        diverged = measure_plain_after_divergence(args, args.batch_sizes, log)
    cost = C.CostModel.from_csv(args.cost, diverged=diverged)
    log("  cost model (ms per pass, k=0..4 | plain after divergence):")
    for B in args.batch_sizes:
        log(f"    batch {B:>2}: " + " ".join(f"{cost.ms(B, k):6.1f}" for k in range(5))
            + f" | {cost.ms(B, 0, True):6.1f}")

    sets = torch.load(os.path.join(args.data_dir, "eval_sets.pt"), weights_only=False)["sets"]
    traces = torch.load(args.traces, weights_only=False)
    K = traces["K"]
    groups = [g for g in sets if f"gen_{g}" in traces["sets"]]
    rows = {g: group_rows(sets, traces, args.variant, g, args.max_new) for g in groups}
    tune = {g: {i: r for i, r in rows[g].items() if i >= args.tune_from} for g in groups}
    prior = prior_from({g: list(tune[g].values()) for g in groups}, K)
    log(f"\nPart 1: tuning on prompts {args.tune_from}+ ({', '.join(f'{g} {len(tune[g])}' for g in groups)} with "
        f"traces); group-agnostic prior acceptance of heads 1..{K}: {prior}")
    cells = {(g, B): batches_of(tune[g], B) for g in groups for B in args.batch_sizes}
    cells = {c: b for c, b in cells.items() if b}
    if not cells:
        raise SystemExit(f"no tuning prompts with acceptance traces (prompts {args.tune_from}+ of {args.traces}); "
                         "lower --tune_from or re-run eval_heads.py with more generation prompts")

    results = {}
    for k in range(K + 1):
        results[f"fixed_{k}"] = evaluate(lambda g, k=k: C.FixedK(k), cells, cost)
    results["accept_only"] = evaluate(lambda g: C.AcceptanceOnly(max_k=K), cells, cost)
    base = results["fixed_0"]
    # lookup tables: best fixed k per (group, batch) and per batch over all groups
    lookup_group = {g: {} for g in groups}
    for (g, B) in cells:
        lookup_group[g][B] = min(range(K + 1), key=lambda k: results[f"fixed_{k}"][(g, B)][0])
    lookup_batch = {}
    for B in args.batch_sizes:
        cs = [c for c in cells if c[1] == B]
        lookup_batch[B] = max(range(K + 1), key=lambda k: geomean([base[c][0] / results[f"fixed_{k}"][c][0] for c in cs]))
    results["lookup_batch"] = evaluate(lambda g: C.Lookup(lookup_batch, "lookup_batch", K), cells, cost)
    results["lookup_group"] = evaluate(lambda g: C.Lookup(lookup_group[g], "lookup_group", K), cells, cost)
    results["adaptive_untuned"] = evaluate(lambda g: C.Adaptive(cost, max_k=K, prior_alpha=prior), cells, cost)
    oracle = {c: min(results[f"fixed_{k}"][c][0] for k in range(K + 1)) for c in cells}

    def summary(res):
        sp = {c: base[c][0] / res[c][0] for c in cells}
        po = {c: oracle[c] / res[c][0] for c in cells}
        return geomean(sp.values()), min(sp.values()), geomean(po.values()), sp, po

    # grid over the adaptive settings
    grid = DEFAULT_GRID if args.grid is None else json.loads(args.grid)
    keys = list(grid)
    configs = [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]
    log(f"  {len(configs)} adaptive settings to try")
    tried = []
    for cfg in configs:
        res = evaluate(lambda g, cfg=cfg: C.Adaptive(cost, max_k=K, prior_alpha=prior, **cfg), cells, cost)
        gm, worst, po, _, _ = summary(res)
        tried.append((cfg, res, gm, worst, po))
    feasible = [t for t in tried if t[3] >= args.max_regression] or tried
    best_cfg, best_res, *_ = max(feasible, key=lambda t: (t[4], t[2]))
    results["adaptive"] = best_res
    log(f"  chosen: {best_cfg}  ({len(feasible)} of {len(tried)} settings never more than "
        f"{(1 - args.max_regression):.0%} slower than plain decoding in any cell)")

    # ---- Part 2: report and config
    log("\nPart 2: simulated decoding speedup over plain decoding on the tuning prompts (prompt pass excluded)")
    log("    " + f"{'method':<18}{'geo-mean':>9}{'worst':>8}{'of oracle':>10}   per cell (group/batch)")
    sim_rows = []
    for m in METHODS:
        gm, worst, po, sp, pco = summary(results[m])
        cells_txt = " ".join(f"{g[:4]}/{B}:{sp[(g, B)]:.2f}" for (g, B) in sorted(cells, key=lambda c: (c[0], c[1])))
        log("    " + f"{m:<18}{gm:>8.3f}x{worst:>7.3f}x{po:>9.1%}   {cells_txt}")
        for c in cells:
            sim_rows.append(dict(method=m, group=c[0], batch=c[1], speedup=round(sp[c], 4), pct_oracle=round(pco[c], 4),
                                 passes=results[m][c][1], mean_k=round(results[m][c][2], 3)))
    HB.write_csv(os.path.join(args.out, "sim.csv"), sim_rows)
    log("\n  lookup tables (best fixed k): per batch " + str(lookup_batch))
    for g in groups:
        log(f"    {g:<9}: {lookup_group[g]}")
    config = {"adaptive": {**best_cfg, "prior_alpha": prior}, "lookup_batch": lookup_batch,
              "lookup_group": lookup_group, "plain_after_divergence_ms": diverged or {},
              "cost_table": args.cost, "tuned_on": f"prompts {args.tune_from}+", "variant": args.variant,
              "created": HB.bb.now()}
    with open(os.path.join(args.out, "controller_config.json"), "w") as fh:
        json.dump(config, fh, indent=1)

    # ---- Part 3: predictions for the live prompts
    n_batches = {int(a): int(b) for a, b in (x.split(":") for x in args.n_batches.split(","))}
    pred_rows = []
    for g in groups:
        live = {i: r for i, r in rows[g].items() if i < args.tune_from}
        for B in args.batch_sizes:
            jobs = HB.batches_for(B, args.n_single, n_batches, len(sets[g]["seqs"]))
            batches = [[live[i] for i in job if i in live] for job in jobs]
            batches = [b for b in batches if b]
            if not batches:
                continue
            for m in METHODS:
                if m.startswith("fixed_"):
                    mk = lambda: C.FixedK(int(m.split("_")[1]))
                elif m == "accept_only":
                    mk = lambda: C.AcceptanceOnly(max_k=K)
                elif m == "lookup_batch":
                    mk = lambda: C.Lookup(lookup_batch, m, K)
                elif m == "lookup_group":
                    mk = lambda: C.Lookup(lookup_group[g], m, K)
                elif m == "adaptive_untuned":
                    mk = lambda: C.Adaptive(cost, max_k=K, prior_alpha=prior)
                else:
                    mk = lambda: C.Adaptive(cost, max_k=K, prior_alpha=prior, **best_cfg)
                ms = sum(simulate(mk(), b, B, cost)[0] for b in batches)
                pred_rows.append(dict(method=m, group=g, batch=B, ms=round(ms, 2)))
    for r in pred_rows:
        b0 = [x for x in pred_rows if x["method"] == "fixed_0" and x["group"] == r["group"] and x["batch"] == r["batch"]]
        r["predicted_speedup"] = round(b0[0]["ms"] / r["ms"], 4)
    HB.write_csv(os.path.join(args.out, "sim_predictions.csv"), pred_rows)
    log(f"\nPart 3: predicted speedups for the live benchmark's prompts -> {os.path.join(args.out, 'sim_predictions.csv')}")
    log(f"\nwrote {args.out}/: controller_config.json, sim.csv, sim_predictions.csv, sim.log ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
