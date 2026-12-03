#!/usr/bin/env python3
"""Step 7: the cost of a pass in context, and what pricing it buys the controller.

Part 1, the model. hpc_bench.py part B measures T(B, k) at one context; run at several (--context 256, 512, 896)
it gives T(B, k, L). The traffic model of the paper's Eq. (1) says the KV cache adds B * L * kappa bytes, so T
should be linear in L for each (B, k). We check it the honest way: fit the line on all contexts but one and predict
the one left out, then report the relative cost of drafts, T(B, k, L) / T(B, 0, L), at every measured context.

Part 2, serving. serve_bench.py run with --policies fixed_0 adaptive adaptive_ctx: adaptive prices every pass at
the reference context (as in steps 4-5), adaptive_ctx at the context its attention reads. Per regime and user count:
throughput, speedup over plain decoding, p99, mean k and the share of busy steps with the heads off, per repeat, so
the gain can be read against the run-to-run spread.

    python compare_ctx.py --tables results/hpc/cost_table.csv results/hpc_ctx256/cost_table.csv \\
        results/hpc_ctx896/cost_table.csv --serving results/serving_ctx

Writes <out> (default: --serving): compare_ctx.csv, compare_ctx.log, ctx_model.csv
"""
import argparse
import csv
import gzip
import os
import statistics

HIGH = {"short": 41, "long": 25}  # busy steps: at least this many active rows (as in compare_serving.py)


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def read(path):
    if not path or not os.path.exists(path):
        return []
    with open(path) as fh:
        return list(csv.DictReader(fh))


def fit(xy):
    """Least-squares line y = a + s x."""
    n = len(xy)
    mx, my = sum(x for x, _ in xy) / n, sum(y for _, y in xy) / n
    sxx = sum((x - mx) ** 2 for x, _ in xy)
    s = sum((x - mx) * (y - my) for x, y in xy) / sxx if sxx else 0.0
    return my - s * mx, s


def model_part(tables, log):
    pts = {}
    for path in tables:
        for r in read(path):
            pts.setdefault((int(r["batch"]), int(r["k"])), {})[int(r["context"])] = float(r["full_pass_ms"])
    ctxs = sorted({L for d in pts.values() for L in d})
    log(f"Part 1: cost of a pass in context. Contexts measured: {ctxs}")
    rows = []
    if len(ctxs) < 2:
        log("  needs cost tables at two or more contexts")
        return rows
    errs = []
    log(f"  {'batch':>5} {'k':>2} " + " ".join(f"{'T@' + str(L):>8}" for L in ctxs) + f" {'ms per 1k ctx':>14} "
        f"{'leave-one-out err':>18}")
    for (B, k), d in sorted(pts.items()):
        if len(d) < 2:
            continue
        a, s = fit(list(d.items()))
        loo = []
        if len(d) >= 3:  # leave one context out, predict it from the others
            for L in d:
                a2, s2 = fit([(x, y) for x, y in d.items() if x != L])
                loo.append(100 * (a2 + s2 * L - d[L]) / d[L])
            errs += [abs(e) for e in loo]
        rows.append(dict(batch=B, k=k, a_ms=round(a, 3), ms_per_1k_ctx=round(1000 * s, 3),
                         loo_err_pct=round(max(loo, key=abs), 2) if loo else "",
                         **{f"ms_{L}": d.get(L, "") for L in ctxs}))
        log(f"  {B:>5} {k:>2} " + " ".join(f"{d[L]:>8.1f}" if L in d else f"{'-':>8}" for L in ctxs)
            + f" {1000 * s:>14.2f} " + (f"{max(loo, key=abs):>+17.1f}%" if loo else f"{'':>18}"))
    if errs:
        log(f"  leave-one-context-out prediction error: median {statistics.median(errs):.1f}%, max {max(errs):.1f}%")
    log("  relative cost of drafting, T(B, k, L) / T(B, 0, L):")
    for B in sorted({b for b, _ in pts}):
        if (B, 0) not in pts:
            continue
        for k in sorted({k for b, k in pts if b == B and k > 0}):
            d0, dk = pts[(B, 0)], pts[(B, k)]
            rr = [f"{L}: {dk[L] / d0[L]:.2f}x" for L in ctxs if L in d0 and L in dk]
            log(f"    batch {B:>2}, k={k}:  " + ",  ".join(rr))
    return rows


def busy_off_share(steps, run_ids, regime):
    """Share of busy decode steps (>= HIGH[regime] active rows) with the heads off."""
    n = off = 0
    for r in steps:
        if r.get("kind") != "decode" or r.get("run_id") not in run_ids or not r.get("n"):
            continue
        if int(r["n"]) >= HIGH.get(regime, 0):
            n += 1
            off += int(r["k"] in ("0", 0))
    return off / n if n else None


def serving_part(d, log):
    runs = [r for r in read(os.path.join(d, "runs.csv")) if r.get("kind", "sweep") == "sweep" and r["status"] == "ok"
            and r["sched"] == "continuous"]
    steps = []
    p = os.path.join(d, "steps.csv.gz")
    if os.path.exists(p):
        with gzip.open(p, "rt") as fh:
            steps = list(csv.DictReader(fh))
    log(f"\nPart 2: serving, adaptive (cost at the reference context) vs adaptive_ctx (cost at the context read)")
    out = []
    cells = sorted({(r["regime"], int(r["users"])) for r in runs}, key=lambda c: (c[0] != "short", c[1]))
    for reg, u in cells:
        rr = [r for r in runs if r["regime"] == reg and int(r["users"]) == u]
        by = {}
        for r in rr:
            by.setdefault(r["policy"], []).append(r)
        if "fixed_0" not in by:
            continue
        plain = statistics.mean(num(r["tok_s"]) for r in by["fixed_0"])
        log(f"  {reg} prompts, {u} users (plain decoding {plain:.0f} tokens/s)")
        res = {}
        for pol in ("fixed_0", "adaptive", "adaptive_ctx"):
            if pol not in by:
                continue
            xs = [num(r["tok_s"]) for r in by[pol]]
            mean = statistics.mean(xs)
            off = busy_off_share(steps, {r["run_id"] for r in by[pol]}, reg)
            row = dict(regime=reg, users=u, policy=pol, repeats=len(xs), tok_s=round(mean, 1),
                       tok_s_runs=" ".join(f"{x:.0f}" for x in xs), speedup=round(mean / plain, 3),
                       lat_p99=round(statistics.mean(num(r["lat_p99"]) for r in by[pol]), 2),
                       mean_k=round(statistics.mean(num(r["mean_k"]) or 0 for r in by[pol]), 2),
                       heads_off_busy=round(off, 3) if off is not None else "")
            res[pol] = row
            out.append(row)
            log(f"    {pol:<13} {mean:7.0f} tokens/s ({row['tok_s_runs']})  {row['speedup']:.3f}x plain  p99 "
                f"{row['lat_p99']:.1f} s  mean k {row['mean_k']:.2f}"
                + (f"  heads off in {100 * off:.0f}% of busy steps" if off is not None else ""))
        if "adaptive" in res and "adaptive_ctx" in res:
            a, c = res["adaptive"], res["adaptive_ctx"]
            log(f"    adaptive_ctx vs adaptive: {100 * (c['tok_s'] / a['tok_s'] - 1):+.1f}% throughput "
                f"(repeats of one policy differ by up to {100 * max_spread(by):.1f}% in this cell)")
    return out


def max_spread(by):
    worst = 0.0
    for rr in by.values():
        xs = [num(r["tok_s"]) for r in rr]
        if len(xs) >= 2 and min(xs) > 0:
            worst = max(worst, max(xs) / min(xs) - 1)
    return worst


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", nargs="+", required=True, help="cost_table.csv at several contexts")
    ap.add_argument("--serving", default=None, help="serve_bench.py results with adaptive and adaptive_ctx")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    out = args.out or args.serving or os.path.dirname(args.tables[0])
    os.makedirs(out, exist_ok=True)
    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    model = model_part(args.tables, log)
    serving = serving_part(args.serving, log) if args.serving else []
    if model:
        with open(os.path.join(out, "ctx_model.csv"), "w", newline="") as fh:
            keys = list(dict.fromkeys(k for r in model for k in r))
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(model)
    with open(os.path.join(out, "compare_ctx.csv"), "w", newline="") as fh:
        keys = ["regime", "users", "policy", "repeats", "tok_s", "tok_s_runs", "speedup", "lat_p99", "mean_k",
                "heads_off_busy"]
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(serving)
    with open(os.path.join(out, "compare_ctx.log"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {out}/compare_ctx.csv, compare_ctx.log, ctx_model.csv")


if __name__ == "__main__":
    main()
