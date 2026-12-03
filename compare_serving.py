#!/usr/bin/env python3
"""Step 5b: compare two serve_bench.py runs (before / after the two serving fixes) and document what changed.

  fix 1  plain steps without a GPU->CPU synchronisation (serve_engine.Engine elide_sync): at one user the GPU is
         launch-bound (step 3), and the step-5 engine waited for the GPU after every step just to learn which rows
         had finished, which a plain step does not need to ask (every row gains exactly one token)
  fix 2  probing while the heads are off (controller.Adaptive probe_off): in step 5 at 64 users the first steps saw
         a low acceptance (the first tokens of the answers), the cautious estimate switched the heads off, and with
         the heads off nothing more was measured, so they stayed off while the load stayed high

Static batching did not change between the runs, so its before/after ratios are the noise floor (drift between runs
on the same machine): a change in a continuous-batching configuration means something only if it is clearly larger.

    python compare_serving.py --before results/serving --after results/serving_v2

Writes results/serving_compare/: compare.csv, compare.log; tables/tab_serving_fix.tex; figures/fig_probe_fix.pdf/.png
"""
import argparse
import csv
import gzip
import os

import bench_baseline as bb
import hpc_bench as HB

KEYS = ["tok_s", "lat_p50", "lat_p99", "ttft_p50", "mean_k", "syncs_per_step", "probes"]
HIGH = {"short": 41, "long": 25}  # "high load": at least this many active rows (most of the pool is busy)


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load_runs(d, name="runs.csv"):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        return []
    with open(p) as fh:
        return list(csv.DictReader(fh))


def load_steps(d):
    p = os.path.join(d, "steps.csv.gz")
    if not os.path.exists(p):
        return {}
    out = {}
    with gzip.open(p, "rt") as fh:
        for s in csv.DictReader(fh):
            out.setdefault(s["run_id"], []).append(s)
    return out


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def by_config(runs):
    """{(regime, users, sched, policy): {key: mean over repeats}} for the runs that finished."""
    groups = {}
    for r in runs:
        if r.get("kind", "sweep") != "sweep" or r["status"] != "ok":
            continue
        groups.setdefault((r["regime"], int(r["users"]), r["sched"], r["policy"]), []).append(r)
    return {c: {k: mean([num(r.get(k)) for r in rr]) for k in KEYS} | {"reps": len(rr), "runs": rr}
            for c, rr in groups.items()}


def high_load_k(runs, steps):
    """Adaptive, continuous, most users: share of decode steps at k = 0 and mean k while the pool is mostly busy."""
    out = {}
    for r in runs:
        if r.get("kind", "sweep") != "sweep" or r["sched"] != "continuous" or r["policy"] != "adaptive":
            continue
        ss = [s for s in steps.get(r["run_id"], []) if s["kind"] == "decode"
              and int(s["n"]) >= HIGH.get(r["regime"], 10 ** 9)]
        if ss:
            key = (r["regime"], int(r["users"]))
            out.setdefault(key, []).append((sum(int(s["k"]) == 0 for s in ss) / len(ss),
                                            sum(int(s["k"]) for s in ss) / len(ss), len(ss)))
    return {k: (mean([a for a, _, _ in v]), mean([b for _, b, _ in v]), sum(c for _, _, c in v)) for k, v in out.items()}


def pct(a, b):
    return None if a is None or b is None or b == 0 else 100 * (a / b - 1)


def fmt(x, f="{:.1f}"):
    return "--" if x is None else f.format(x)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--before", default="results/serving")
    ap.add_argument("--after", default="results/serving_v2")
    ap.add_argument("--out", default="results/serving_compare")
    ap.add_argument("--tables", default="tables")
    ap.add_argument("--figures", default="figures")
    args = ap.parse_args(argv)
    for d in (args.out, args.tables, args.figures):
        os.makedirs(d, exist_ok=True)
    log = bb.Logger(os.path.join(args.out, "compare.log"))
    R0, R1 = load_runs(args.before), load_runs(args.after)
    if not R0 or not R1:
        raise SystemExit(f"need runs.csv in both {args.before} and {args.after}")
    A, B = by_config(R0), by_config(R1)
    log(f"===== {bb.now()}  compare_serving.py  before={args.before}  after={args.after}")

    # ---- every configuration
    rows = []
    for c in sorted(set(A) & set(B), key=lambda c: (c[0], c[1], c[2] != "static", c[3])):
        a, b = A[c], B[c]
        rows.append(dict(regime=c[0], users=c[1], sched=c[2], policy=c[3],
                         **{f"{k}_before": None if a[k] is None else round(a[k], 4) for k in KEYS},
                         **{f"{k}_after": None if b[k] is None else round(b[k], 4) for k in KEYS},
                         tok_s_change_pct=None if pct(b["tok_s"], a["tok_s"]) is None else round(pct(b["tok_s"], a["tok_s"]), 2),
                         p99_change_pct=None if pct(b["lat_p99"], a["lat_p99"]) is None else round(pct(b["lat_p99"], a["lat_p99"]), 2)))
    HB.write_csv(os.path.join(args.out, "compare.csv"), rows)
    log("\nthroughput (tokens/s) and p99 latency (s), before -> after (mean over repeats):")
    log(f"  {'regime':<6}{'users':>6}  {'configuration':<26}{'tok/s before':>13}{'after':>9}{'change':>9}"
        f"{'p99 before':>12}{'after':>8}")
    for r in rows:
        log(f"  {r['regime']:<6}{r['users']:>6}  {r['sched'] + ' ' + r['policy']:<26}{fmt(r['tok_s_before']):>13}"
            f"{fmt(r['tok_s_after']):>9}{fmt(r['tok_s_change_pct'], '{:+.1f}%'):>9}{fmt(r['lat_p99_before'], '{:.2f}'):>12}"
            f"{fmt(r['lat_p99_after'], '{:.2f}'):>8}")

    # ---- noise floor: static batching did not change
    st = [r["tok_s_change_pct"] for r in rows if r["sched"] == "static" and r["tok_s_change_pct"] is not None]
    noise = (mean(st), min(st), max(st)) if st else (None, None, None)
    rep_spread = []
    for d in (A, B):
        for c, v in d.items():
            ts = [num(x["tok_s"]) for x in v["runs"]]
            if len(ts) > 1 and min(ts) > 0:
                rep_spread.append(100 * (max(ts) / min(ts) - 1))
    log(f"\nnoise floor: static batching (unchanged code) changed by {fmt(noise[0], '{:+.1f}')}% on average "
        f"({fmt(noise[1], '{:+.1f}')}% to {fmt(noise[2], '{:+.1f}')}%) between the runs; repeats of one configuration "
        f"within a run differ by up to {fmt(max(rep_spread) if rep_spread else None)}% (median "
        f"{fmt(sorted(rep_spread)[len(rep_spread) // 2] if rep_spread else None)}%)")

    # ---- fix 1: plain steps without synchronisation
    log("\nfix 1 - plain steps without a GPU->CPU synchronisation (continuous batching, plain decoding):")
    fix1 = []
    for g in sorted({c[0] for c in B}):
        for u in sorted({c[1] for c in B if c[0] == g}):
            cp0, cp1 = A.get((g, u, "continuous", "fixed_0")), B.get((g, u, "continuous", "fixed_0"))
            sp0, sp1 = A.get((g, u, "static", "fixed_0")), B.get((g, u, "static", "fixed_0"))
            if not (cp0 and cp1):
                continue
            gap0 = cp0["tok_s"] / sp0["tok_s"] if sp0 and sp0["tok_s"] else None
            gap1 = cp1["tok_s"] / sp1["tok_s"] if sp1 and sp1["tok_s"] else None
            fix1.append(dict(regime=g, users=u, before=cp0["tok_s"], after=cp1["tok_s"], gap0=gap0, gap1=gap1,
                             syncs=cp1["syncs_per_step"]))
            log(f"  {g:<6}{u:>4} users: {cp0['tok_s']:7.1f} -> {cp1['tok_s']:7.1f} tok/s ({pct(cp1['tok_s'], cp0['tok_s']):+.1f}%); "
                f"vs static plain {fmt(gap0, '{:.2f}')}x -> {fmt(gap1, '{:.2f}')}x; GPU syncs per step now "
                f"{fmt(cp1['syncs_per_step'], '{:.2f}')} (before: at least 1)")

    # ---- fix 2: probing while the heads are off
    k0, k1 = high_load_k(R0, load_steps(args.before)), high_load_k(R1, load_steps(args.after))
    log("\nfix 2 - probing while the heads are off (continuous batching, adaptive), while most of the pool is busy "
        f"(short >= {HIGH['short']} rows, long >= {HIGH['long']} rows):")
    fix2 = []
    for key in sorted(set(k0) | set(k1)):
        g, u = key
        a, b = A.get((g, u, "continuous", "adaptive")), B.get((g, u, "continuous", "adaptive"))
        p0, p1 = A.get((g, u, "continuous", "fixed_0")), B.get((g, u, "continuous", "fixed_0"))
        e0, e1 = k0.get(key), k1.get(key)
        fix2.append(dict(regime=g, users=u, k0_before=e0 and e0[0], k0_after=e1 and e1[0], k_before=e0 and e0[1],
                         k_after=e1 and e1[1], tok_before=a and a["tok_s"], tok_after=b and b["tok_s"],
                         sp_before=a and p0 and a["tok_s"] / p0["tok_s"], sp_after=b and p1 and b["tok_s"] / p1["tok_s"],
                         p99_before=a and a["lat_p99"], p99_after=b and b["lat_p99"], probes=b and b["probes"]))
        f = fix2[-1]
        log(f"  {g:<6}{u:>4} users: steps with the heads off {fmt(f['k0_before'] and 100 * f['k0_before'], '{:.0f}')}% -> "
            f"{fmt(f['k0_after'] and 100 * f['k0_after'], '{:.0f}')}%, mean k {fmt(f['k_before'], '{:.2f}')} -> "
            f"{fmt(f['k_after'], '{:.2f}')}; speedup over plain {fmt(f['sp_before'], '{:.2f}')}x -> "
            f"{fmt(f['sp_after'], '{:.2f}')}x; p99 {fmt(f['p99_before'], '{:.2f}')} -> {fmt(f['p99_after'], '{:.2f}')} s; "
            f"probes per run {fmt(f['probes'], '{:.0f}')}")

    # ---- the ramp
    r0, r1 = load_runs(args.before, "ramp_runs.csv"), load_runs(args.after, "ramp_runs.csv")
    if r0 and r1:
        log("\nload ramp (tokens/s, p99 latency):")
        for p in dict.fromkeys(x["policy"] for x in r0 + r1):
            a = next((x for x in r0 if x["policy"] == p), None)
            b = next((x for x in r1 if x["policy"] == p), None)
            if a and b:
                log(f"  {p:<13} {float(a['tok_s']):7.1f} -> {float(b['tok_s']):7.1f} tok/s "
                    f"({pct(float(b['tok_s']), float(a['tok_s'])):+.1f}%), p99 {float(a['lat_p99']):.2f} -> "
                    f"{float(b['lat_p99']):.2f} s")

    tab_fix(fix1, fix2, noise, args.tables)
    # the figure shows the regime where probing actually acted (probes in the second run, biggest drop of the
    # heads-off share); short prompts when none did
    acted = [f for f in fix2 if f["probes"] and f["k0_before"] is not None and f["k0_after"] is not None]
    regime = max(acted, key=lambda f: f["k0_before"] - f["k0_after"])["regime"] if acted else "short"
    fig_probe_fix(R0, R1, load_steps(args.before), load_steps(args.after), args.figures, regime)
    log(f"\nwrote {args.out}/compare.csv, compare.log, {args.tables}/tab_serving_fix.tex, {args.figures}/fig_probe_fix")


def tab_fix(fix1, fix2, noise, out):
    L = [r"\begin{tabular}{llrrr}", r"\hline", r"Fix & Case & Before & After & Change \\", r"\hline"]
    for f in fix1:
        if f["users"] == min(x["users"] for x in fix1 if x["regime"] == f["regime"]):
            L.append(rf"No sync on plain steps & {f['regime'].capitalize()}, {f['users']} user, tok/s & {f['before']:.1f} & "
                     rf"{f['after']:.1f} & {pct(f['after'], f['before']):+.1f}\% \\")
            if f["gap0"] and f["gap1"]:
                L.append(rf" & \quad vs.\ static plain & {f['gap0']:.2f}$\times$ & {f['gap1']:.2f}$\times$ & \\")
    for f in fix2:
        if f["users"] != max(x["users"] for x in fix2 if x["regime"] == f["regime"]):
            continue
        if f["k0_before"] is not None and f["k0_after"] is not None:
            L.append(rf"Probe when heads off & {f['regime'].capitalize()}, {f['users']} users, steps at $k{{=}}0$ & "
                     rf"{100 * f['k0_before']:.0f}\% & {100 * f['k0_after']:.0f}\% & \\")
        if f["sp_before"] and f["sp_after"]:
            L.append(rf" & \quad speedup over plain & {f['sp_before']:.2f}$\times$ & {f['sp_after']:.2f}$\times$ & \\")
    if noise[0] is not None:
        L.append(r"\hline")
        L.append(rf"(unchanged) & Static batching, tok/s & & & {noise[0]:+.1f}\% \\")
    L += [r"\hline", r"\end{tabular}"]
    with open(os.path.join(out, "tab_serving_fix.tex"), "w") as fh:
        fh.write("% step 5 -> step 5b (compare_serving.py); 'unchanged' = mean change of the static-batching runs, whose\n"
                 "% code did not change: the noise floor between the two runs\n" + "\n".join(L) + "\n")


def fig_probe_fix(R0, R1, S0, S1, out, regime="short"):
    """k and active rows over the decode steps of the adaptive run at the most users, before and after."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    import plot_hpc as P

    P.style(plt)

    def pick(R, S):
        cand = [r for r in R if r.get("kind", "sweep") == "sweep" and r["sched"] == "continuous"
                and r["policy"] == "adaptive" and r["regime"] == regime and r["rep"] == "0"]
        if not cand:
            return None
        r = max(cand, key=lambda r: int(r["users"]))
        return r, [s for s in S.get(r["run_id"], []) if s["kind"] == "decode"]

    a, b = pick(R0, S0), pick(R1, S1)
    if not a or not b:
        return
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 2.5), sharex=True)
    for ax, (r, ss), title in ((axes[0], a, "Step 5: no probing"), (axes[1], b, "Step 5b: probe while heads are off")):
        x = list(range(len(ss)))
        ax2 = ax.twinx()
        ax2.fill_between(x, [int(s["n"]) for s in ss], step="post", color="#e9e9e9", lw=0, zorder=0)
        ax2.set_ylim(0, 70)
        ax2.set_ylabel("Active", fontsize=6.5, color=P.INK2)
        ax2.tick_params(labelsize=6)
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.step(x, [int(s["k"]) for s in ss], where="post", color=P.SLOTS[0], lw=1.0)
        ax.set_ylim(-0.3, 4.3)
        ax.set_yticks(range(5))
        ax.set_ylabel("k")
        np_ = r.get("probes")
        probes = f", {np_} probe{'' if np_ == '1' else 's'}" if np_ not in (None, "", "0") else ""
        ax.set_title(f"{title} ({regime} prompts, {r['users']} users{probes})", fontsize=7, color=P.INK)
    axes[1].set_xlabel("Decoding step")
    fig.tight_layout(h_pad=0.5)
    P.save(fig, out, "fig_probe_fix")
    plt.close(fig)


if __name__ == "__main__":
    main()
