#!/usr/bin/env python3
"""Paper figures and tables from hpc_bench.py's results (one command).

    python plot_hpc.py                        # results/hpc -> figures/*.pdf (+ .png), tables/*.tex
    python plot_hpc.py --results results/hpc --batch 16
    python plot_hpc.py --controller results/controller     # step 4 figure and table (default location)

  fig_roofline     achieved TFLOP/s of the forward pass vs arithmetic intensity, every (batch, k), on the
                   measured roofline of this GPU (bandwidth slope and matrix-multiply ceiling)
  fig_gains        throughput relative to Hugging Face plain decoding, per prompt group: our plain decoding
                   (system gain) and our speculative decoding with the best fixed k (speculation gain on top)
  fig_speedup      best fixed-k speedup over our plain decoding, and its parallel efficiency speedup/(k+1),
                   vs batch size, per prompt group
  fig_breakdown    time of one decoder pass split into draft / verify / logits / accept / bookkeeping / sync
                   (CPU side), with the GPU kernel time and how busy the GPU is
  tab_ablation.tex  ms per pass for each system fix
  tab_sweep.tex     end-to-end results per group and batch size, with peak memory and an outcome column
  tab_breakdown.tex the time breakdown as numbers (wall, GPU kernel time, GPU busy, CPU share per part)
  tab_config.tex    hardware, measured peaks, software versions, model, heads, engine and workload
  fig_controller    (step 4, bench_controller.py) speedup over plain decoding vs batch size per prompt group: the
                    adaptive controller (95% CI), the acceptance-only rule, the per-batch lookup and the oracle
  fig_controller_eff the heads vs the GPU per batch size: tokens per pass and work efficiency (share of the
                    token positions a pass computes that become output) for the three strategies and the oracle
  tab_controller.tex every draft-length method over all cells: speedup, worst cell, % of the oracle, mean k,
                    tokens per pass, draft hit rate, work efficiency, controller cost per decision
  tab_efficiency.tex the three strategies at the smallest and largest batch: tokens per pass, work efficiency, speedup

Needs matplotlib (pip install matplotlib).
"""
import argparse
import csv
import json
import os

# light-mode chart chrome and validated palettes (categorical slots in fixed order; one-hue ordinal ramp)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BATCH_RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
GROUP_NAMES = {"wikitext": "WikiText", "gsm8k": "GSM8K", "mmlu_pro": "MMLU-Pro", "supergpqa": "SuperGPQA"}
GROUP_TICKS = {"wikitext": "Wiki-\nText", "gsm8k": "GSM8K", "mmlu_pro": "MMLU-\nPro", "supergpqa": "Super-\nGPQA"}
PART_NAMES = {"draft": "draft heads", "verify": "verify pass", "logits": "output layer", "accept": "accept",
              "bookkeeping": "bookkeeping", "sync": "GPU→CPU sync"}


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = int(v)
            except (TypeError, ValueError):
                try:
                    r[k] = float(v)
                except (TypeError, ValueError):
                    pass
    return rows


def style(plt):
    plt.rcParams.update({
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.grid": True, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42})


def label_ends(ax, items, min_gap=0.075, dx=0.018):
    """Direct labels next to line ends, items = [(x, y, text)] in data coordinates; labels are spread
    vertically (axes fraction) so they never overlap."""
    ax.get_xlim(), ax.get_ylim()  # settle autoscaling before converting coordinates
    to_axes = ax.transAxes.inverted()
    pts = sorted(((*to_axes.transform(ax.transData.transform((x, y))), x, y, t) for x, y, t in items),
                 key=lambda p: p[1])
    placed = []
    for ax_x, ax_y, x, y, t in pts:
        for px, py in placed:
            if abs(px - ax_x) < 0.2 and ax_y - py < min_gap:
                ax_y = py + min_gap
        placed.append((ax_x, ax_y))
        ax.annotate(t, xy=(x, y), xytext=(ax_x + dx, ax_y), textcoords="axes fraction", fontsize=6.3, color=INK,
                    va="center", ha="left")


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    print(f"  wrote {os.path.join(out, name)}.pdf/.png")


# --------------------------------------------------------------------- figures
def fig_roofline(plt, cost, peaks, out, ablation=None, height=2.45):
    """Roofline in the style of the course's roofline lecture: log-log axes in a closed frame with inward ticks,
    a black roof (I * b_S and P_peak) with its knee, a dash-dot ceiling for the launch-bound batch-1 steps, every
    measured step (k = 0..4 drafted tokens per batch), and numbered arrows that track the optimizations:
    (1) engine fixes at batch 64 (Hugging Face -> ours, from ablation.csv), (2) drafting at batch 1, and
    (3) drafting at batch 64, which crosses the knee."""
    import math
    import statistics
    if not cost or not peaks:
        print("  roofline: needs cost_table.csv and gpu_peaks.json (hpc_bench.py parts A and B)")
        return
    RED, GREEN, GOLD = "#c62828", "#2e7d32", "#f2a600"
    bw, top, ridge = peaks["bandwidth_gbs"], peaks["matmul_tflops"], peaks["ridge_flops_per_byte"]
    fig, ax = plt.subplots(figsize=(3.45, height))
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(INK)
        sp.set_linewidth(0.8)
    ax.grid(False)
    ax.tick_params(which="both", direction="in", top=True, right=True, colors=INK, labelcolor=INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    lo, hi, ylo, yhi = 0.4, 1200, 0.04, 75
    ax.set_xlim(lo, hi)
    ax.set_ylim(ylo, yhi)

    def angle(x, slope_pts):
        p1, p2 = ax.transData.transform(slope_pts)
        return math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))

    # roof: memory-bandwidth slope up to the knee, then the compute peak (dotted to the left, as in the lecture)
    ax.plot([lo, ridge], [bw * lo / 1000, top], color=INK, lw=1.7, solid_capstyle="butt", zorder=3)
    ax.plot([ridge, hi], [top, top], color=INK, lw=1.7, solid_capstyle="butt", zorder=3)
    ax.plot([lo * 6, ridge], [top, top], color=INK, lw=0.7, ls=(0, (1, 2)), zorder=2)
    ax.plot([ridge], [top], marker="o", ms=5.5, color=GOLD, mec=INK, mew=0.6, zorder=7)
    # ridge, marked as in the lecture's A100 slide: a red line from the axis up to the knee
    ax.plot([ridge, ridge], [ylo, top], color=RED, lw=0.8, ls=(0, (4, 2)), zorder=1)
    ax.text(ridge / 1.08, 0.4, f"ridge {ridge:.0f} FLOP/B", rotation=90, color=RED, fontsize=6.0, ha="right",
            va="bottom")
    ax.text(hi / 1.15, top * 1.2, f"$P_{{\\mathrm{{peak}}}}$ = {top:.1f} TFLOP/s (bf16)", ha="right",
            va="bottom", fontsize=6.4, color=INK)
    x0 = 1.6
    ax.annotate(f"$I \\cdot b_S$,  $b_S$ = {bw:.0f} GB/s", xy=(x0, bw * x0 / 1000), xytext=(0, 3.5),
                textcoords="offset points", rotation=angle(x0, [(x0, bw * x0 / 1000), (x0 * 2, bw * x0 / 500)]),
                rotation_mode="anchor", fontsize=6.4, color=INK, ha="left", va="bottom")

    # ceiling: the small-batch steps are launch-bound and reach only an effective bandwidth below b_S
    b1 = [r for r in cost if r["batch"] == 1]
    beff = statistics.median(r["gbs"] for r in b1)
    xc = top * 1000 / beff
    ax.plot([lo, xc], [beff * lo / 1000, top], color=INK2, lw=0.9, ls=(0, (5, 2, 1, 2)), zorder=2)
    x1 = 0.85
    ax.annotate(f"launch-bound ceiling ({beff:.0f} GB/s)", xy=(x1, beff * x1 / 1000), xytext=(0, -3.5),
                textcoords="offset points", rotation=angle(x1, [(x1, beff * x1 / 1000), (x1 * 2, beff * x1 / 500)]),
                rotation_mode="anchor", fontsize=5.9, color=INK2, ha="left", va="top")

    # measured steps, ours: one marker per (batch, k)
    batches = sorted({r["batch"] for r in cost})
    pt = {}
    for i, B in enumerate(batches):
        rr = sorted([r for r in cost if r["batch"] == B], key=lambda r: r["k"])
        c = BATCH_RAMP[min(i, len(BATCH_RAMP) - 1)]
        ax.scatter([r["intensity"] for r in rr], [r["tflops"] for r in rr], s=13, color=c, edgecolor="white",
                   linewidth=0.5, zorder=5, label=f"batch {B}")
        for r in rr:
            pt[(B, r["k"])] = (r["intensity"], r["tflops"], r["gflop"])

    def arrow(p, q, color=INK, rad=0.0):
        ax.annotate("", xy=q, xytext=p, zorder=6,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, mutation_scale=7, shrinkA=3, shrinkB=3,
                                    connectionstyle=f"arc3,rad={rad}"))

    def badge(x, y, n, dx=0, dy=0):
        ax.annotate(str(n), xy=(x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.0, color=INK,
                    ha="center", va="center", fontweight="bold", zorder=8,
                    bbox=dict(boxstyle="circle,pad=0.18", fc="white", ec=INK, lw=0.6))

    def mid(p, q):
        return math.sqrt(p[0] * q[0]), math.sqrt(p[1] * q[1])

    # (1) engine fixes at batch 64: Hugging Face (red, hatched) -> ours (green), same work, so a vertical move
    if ablation:
        get = lambda cfg, case: next((float(r["pass_ms"]) for r in ablation if r["config"] == cfg
                                      and int(r["batch"]) == 64 and r["case"] == case), None)
        first = True
        for case, k in (("plain_padded", 0), ("spec_k3", 3)):
            t_hf, t_ours = get("hf_sdpa", case), get("slot_fold", case)
            if not (t_hf and t_ours and (64, k) in pt):
                continue
            x, _, gf = pt[(64, k)]
            p, q = (x, gf / t_hf), (x, gf / t_ours)
            ax.scatter([p[0]], [p[1]], s=30, facecolor="white", edgecolor=RED, hatch="//////", linewidth=0.8,
                       zorder=6, label="Hugging Face" if first else None)
            ax.scatter([q[0]], [q[1]], s=18, facecolor=GREEN, edgecolor="white", linewidth=0.5, zorder=6,
                       label="after fixes" if first else None)
            arrow(p, q)
            badge(*mid(p, q), 1, dx=-6 if k == 0 else 6)
            first = False
    # (2) drafting at batch 1 and (3) at batch 64: more tokens per weight byte, so the point moves right
    for B, n, dx, dy in ((batches[0], 2, -5, 9), (batches[-1], 3, -5, 9)):
        if (B, 0) in pt and (B, 4) in pt:
            p, q = pt[(B, 0)][:2], pt[(B, 4)][:2]
            arrow(p, q, rad=-0.3)
            mx, my = mid(p, q)
            badge(mx, my, n, dx=dx, dy=dy)

    ax.legend(loc="lower right", ncol=2, fontsize=5.7, handletextpad=0.2, columnspacing=0.8, borderaxespad=0.4,
              scatterpoints=1, frameon=True, framealpha=1, edgecolor=INK, fancybox=False).get_frame().set_linewidth(0.5)
    ax.set_xlabel("Arithmetic intensity $I$ [FLOP/byte]", color=INK)
    ax.set_ylabel("Performance $P$ [TFLOP/s]", color=INK)
    save(fig, out, "fig_roofline")
    plt.close(fig)


def best_rows(sweep):
    """Per (group, batch): HF plain, our plain (k=0), the best fixed k (k=0 allowed: speculation off) and the
    best speculative k (k >= 1), plus out-of-memory status."""
    out = {}
    for r in sweep:
        d = out.setdefault((r["group"], r["batch"]), {})
        if r.get("status") == "OOM":
            d["oom_hf" if r["k"] == "hf" else "oom"] = True
            continue
        if r.get("status") != "ok":
            continue
        if r["k"] == "hf":
            d["hf"] = r
        elif r["k"] == 0:
            d["plain"] = r
        if isinstance(r["k"], int) and r.get("speedup", "") != "":
            if "best" not in d or r["speedup"] > d["best"]["speedup"]:
                d["best"] = r
            if r["k"] >= 1 and ("spec" not in d or r["speedup"] > d["spec"]["speedup"]):
                d["spec"] = r
    return out


def fig_gains(plt, sweep, out, batches):
    best = best_rows(sweep)
    groups = [g for g in GROUP_NAMES if any(k[0] == g for k in best)]
    batches = [B for B in batches if any(k[1] == B for k in best)]
    if not groups or not batches:
        print("  gains: needs sweep.csv (hpc_bench.py part D)")
        return
    fig, axes = plt.subplots(1, len(batches), figsize=(2.35 * len(batches), 2.0), sharey=True, squeeze=False)
    labels = ["Hugging Face plain", "ours, plain (system fixes)", "ours, speculative (best fixed k)"]
    ymax = 1.0
    for ax, B in zip(axes[0], batches):
        w = 0.26
        for gi, g in enumerate(groups):
            d = best.get((g, B))
            if not d or "hf" not in d or "plain" not in d:
                ax.text(gi, 0.1, "does not\nfit", ha="center", va="bottom", fontsize=6, color=INK2)
                continue
            vals = [1.0, d["plain"]["tok_s"] / d["hf"]["tok_s"], d["best"]["tok_s"] / d["hf"]["tok_s"]]
            ymax = max(ymax, vals[-1])
            for j, v in enumerate(vals):
                ax.bar(gi + (j - 1) * w, v, w * 0.92, color=SLOTS[j], edgecolor="white", linewidth=0.6,
                       label=labels[j] if gi == 0 else None)
            ax.text(gi + w, vals[-1], f"{vals[-1]:.2f}×\nk={d['best']['k']}", ha="center", va="bottom", fontsize=5.8,
                    color=INK)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([GROUP_TICKS[g] for g in groups], fontsize=6.3)
        ax.set_title(f"batch {B}", color=INK)
        ax.axhline(1.0, color=AXIS, lw=0.6, zorder=0)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("Throughput vs Hugging Face plain (×)")
    axes[0][0].set_ylim(0, ymax * 1.22)
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=6.5,
               handlelength=1.0, columnspacing=1.2)
    save(fig, out, "fig_gains")
    plt.close(fig)


def fig_speedup(plt, sweep, out):
    """Best speculative k (k >= 1) per group and batch size: its speedup (below 1 = speculation loses) and its
    parallel efficiency speedup / (k+1). k = 0 is left out: its efficiency is 100% by definition."""
    best = best_rows(sweep)
    groups = [g for g in GROUP_NAMES if any(k[0] == g and "spec" in d for k, d in best.items())]
    if not groups:
        print("  speedup: needs sweep.csv (hpc_bench.py part D)")
        return
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.45, 3.3), sharex=True)
    ends1, ends2 = [], []
    for gi, g in enumerate(GROUP_NAMES):
        if g not in groups:
            continue
        pts = sorted((B, d["spec"]) for (gg, B), d in best.items() if gg == g and "spec" in d)
        xs = [B for B, _ in pts]
        c = SLOTS[gi]
        a1.plot(xs, [r["speedup"] for _, r in pts], color=c, lw=1.1, marker="o", ms=3.2, markeredgecolor="white",
                markeredgewidth=0.6, label=GROUP_NAMES[g])
        a2.plot(xs, [r["efficiency"] * 100 for _, r in pts], color=c, lw=1.1, marker="o", ms=3.2,
                markeredgecolor="white", markeredgewidth=0.6)
        ends1.append((xs[-1], pts[-1][1]["speedup"], GROUP_NAMES[g]))
        ends2.append((xs[-1], pts[-1][1]["efficiency"] * 100, GROUP_NAMES[g]))
    a1.axhline(1.0, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=0)
    a1.text(0.02, 1.0, "plain decoding", transform=a1.get_yaxis_transform(), fontsize=5.8, color=INK2,
            va="bottom")
    a1.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=6.3, handlelength=1.2,
              columnspacing=0.9)
    a1.set_ylabel("Speedup, best k ≥ 1 (×)")
    a2.set_ylabel("Parallel efficiency (%)")
    a2.set_xscale("log", base=2)
    a2.set_xlabel("Batch size")
    xt = sorted({B for (_, B), d in best.items() if "spec" in d})
    a2.set_xticks(xt)
    a2.set_xticklabels([str(x) for x in xt])
    for a in (a1, a2):
        a.set_xlim(min(xt) / 1.3, max(xt) * 2.6)
    label_ends(a1, ends1, min_gap=0.09)
    label_ends(a2, ends2, min_gap=0.09)
    save(fig, out, "fig_speedup")
    plt.close(fig)


# the profiler roughly doubles CPU-side times, so only each part's SHARE of the CPU time is used, scaled to the
# wall time measured without the profiler; GPU kernel times are not inflated and are used as measured
BD_PARTS = [("verify pass", ["verify"]), ("output layer", ["logits"]), ("draft heads", ["draft"]),
            ("accept + bookkeeping", ["accept", "bookkeeping"]), ("GPU→CPU sync", ["sync"])]


def bd_shares(r):
    tot = sum(r[f"{x}_cpu"] for _, xs in BD_PARTS for x in xs) or 1.0
    return [sum(r[f"{x}_cpu"] for x in xs) / tot for _, xs in BD_PARTS]


def bd_gpu(r):
    return sum(r[f"{x}_gpu"] for _, xs in BD_PARTS for x in xs)


def fig_breakdown(plt, bd, out):
    if not bd:
        print("  breakdown: needs breakdown.csv (hpc_bench.py part E)")
        return
    fig, ax = plt.subplots(figsize=(3.45, 0.55 + 0.38 * len(bd)))
    for i, r in enumerate(bd):
        left, wall = 0.0, r["wall_ms_per_pass"]
        for j, ((name, _), sh) in enumerate(zip(BD_PARTS, bd_shares(r))):
            ax.barh(i, sh * wall, 0.62, left=left, color=SLOTS[j], edgecolor="white", linewidth=0.6,
                    label=name if i == 0 else None)
            left += sh * wall
        gpu = bd_gpu(r)
        ax.plot([gpu, gpu], [i - 0.38, i + 0.38], color=INK, lw=1.2)
        ax.text(wall * 1.03, i, f"{wall:.1f} ms\nGPU busy {r['gpu_busy']:.0%}", va="center", fontsize=5.8, color=INK)
    ax.set_yticks(range(len(bd)))
    ax.set_yticklabels([f"{GROUP_NAMES.get(r['group'], r['group'])}\nB={r['batch']}, k={r['k']}" for r in bd],
                       fontsize=6.3)
    ax.invert_yaxis()
    ax.set_xlabel("ms per pass: CPU time split, scaled to wall time; tick = GPU kernel time")
    ax.set_xlim(0, max(r["wall_ms_per_pass"] for r in bd) * 1.35)
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=6, handlelength=1.0,
              columnspacing=0.8)
    save(fig, out, "fig_breakdown")
    plt.close(fig)


# ---------------------------------------------------------------------- tables
def tab_ablation(abl, out):
    if not abl:
        return
    cols = []
    for r in abl:
        if (r["batch"], r["case"]) not in cols:
            cols.append((r["batch"], r["case"]))
    configs = []
    for r in abl:
        if r["config"] not in [c for c, _ in configs]:
            configs.append((r["config"], r["description"]))
    head = " & ".join(f"B={B} {c.replace('_', ' ')}" for B, c in cols)
    lines = [r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\hline", f"Configuration & {head} \\\\", r"\hline"]
    for key, name in configs:
        cells = []
        for B, c in cols:
            v = [r for r in abl if r["config"] == key and r["batch"] == B and r["case"] == c]
            cells.append(f"{v[0]['pass_ms']:.1f}" if v else "--")
        lines.append(name.replace("+", r"$+$").replace("_", r"\_") + " & " + " & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    with open(os.path.join(out, "tab_ablation.tex"), "w") as fh:
        fh.write("% ms per decoder pass (forward + draft heads)\n" + "\n".join(lines) + "\n")
    print(f"  wrote {os.path.join(out, 'tab_ablation.tex')}")


def tab_sweep(sweep, out):
    """End-to-end results with peak memory and an outcome column (what fits)."""
    best = best_rows(sweep)
    if not best:
        return
    lines = [r"\begin{tabular}{llrrrrrrrl}", r"\hline",
             r"Group & $B$ & HF tok/s & Ours tok/s & Best $k$ & Speedup & Eff. & Straggler & Peak GiB & Outcome \\",
             r"\hline"]
    for g in GROUP_NAMES:
        for (gg, B), d in sorted(best.items(), key=lambda x: x[0][1]):
            if gg != g:
                continue
            if d.get("oom") or "best" not in d:
                outcome = "OOM (both)" if d.get("oom_hf") or "hf" not in d else "OOM (ours)"
                lines.append(f"{GROUP_NAMES[g]} & {B} & -- & -- & -- & -- & -- & -- & -- & {outcome} \\\\")
                continue
            b, hf = d["best"], d.get("hf")
            eff = f"{b['efficiency'] * 100:.0f}\\%" if b["k"] else "--"
            outcome = ("fits" if hf else "fits; HF OOM") + ("" if b["k"] else ", speculation off")
            lines.append(f"{GROUP_NAMES[g]} & {B} & {hf['tok_s']:.0f} & " if hf else f"{GROUP_NAMES[g]} & {B} & -- & ")
            lines[-1] += (f"{d['plain']['tok_s']:.0f} & {b['k']} & {b['speedup']:.2f}$\\times$ & {eff} & "
                          f"{b['straggler']:.2f} & {d['plain'].get('peak_gib', 0):.1f} & {outcome} \\\\")
    lines += [r"\hline", r"\end{tabular}"]
    with open(os.path.join(out, "tab_sweep.tex"), "w") as fh:
        fh.write("% end-to-end per group and batch size; Speedup and Eff. = best fixed k over our plain decoding;\n"
                 "% Straggler = batch passes / mean passes per row; Peak = GPU memory of our plain decoding\n"
                 + "\n".join(lines) + "\n")
    print(f"  wrote {os.path.join(out, 'tab_sweep.tex')}")


def tab_breakdown(bd, out):
    if not bd:
        return
    names = [n for n, _ in BD_PARTS]
    lines = [r"\begin{tabular}{lrrr" + "r" * len(names) + "}", r"\hline",
             r"Configuration & Wall ms & GPU ms & GPU busy & " + " & ".join(n.replace("→", r"$\to$")
                                                                         for n in names) + r" \\", r"\hline"]
    for r in bd:
        cfg = f"{GROUP_NAMES.get(r['group'], r['group'])} $B$={r['batch']} $k$={r['k']}"
        lines.append(f"{cfg} & {r['wall_ms_per_pass']:.1f} & {bd_gpu(r):.1f} & {r['gpu_busy'] * 100:.0f}\\% & "
                     + " & ".join(f"{x * 100:.0f}\\%" for x in bd_shares(r)) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    with open(os.path.join(out, "tab_breakdown.tex"), "w") as fh:
        fh.write("% per decoder pass: wall time (no profiler), GPU kernel time, and each part's share of CPU time\n"
                 + "\n".join(lines) + "\n")
    print(f"  wrote {os.path.join(out, 'tab_breakdown.tex')}")


def heads_info(meta):
    """Number of heads, head vocabulary and layers read: from the run metadata, or from the heads file."""
    if meta.get("heads_info"):
        return meta["heads_info"]
    path = meta.get("args", {}).get("heads")
    try:
        import torch
        p = torch.load(path, map_location="cpu", weights_only=False)
        ids = p.get("head_vocab_ids")
        return dict(variant=os.path.basename(os.path.dirname(path)), num_heads=p["config"]["num_heads"],
                    head_vocab=len(ids) if ids is not None else None, extra_layers=p.get("extra_layers"), fused=True)
    except Exception:
        return dict(variant=os.path.basename(os.path.dirname(path or "")))


def tab_config(meta, out):
    if not meta:
        return
    hw, pk, a, bm = meta.get("hardware", {}), meta.get("peaks") or {}, meta.get("args", {}), meta.get("base_model", {})
    hi = heads_info(meta)
    mem = hw.get("memory", {})
    rows = [("GPU", f"{hw.get('gpu', '?')}, {hw.get('vram_gib', '?')} GiB"
             + (f" (PyTorch capped at {mem['cap_gib']:.2f} GiB)" if mem.get("cap_gib") else ""))]
    if pk:
        rows += [("Measured peaks", f"{pk['bandwidth_gbs']:.0f} GB/s copy, {pk['matmul_tflops']:.1f} TFLOP/s bf16 matmul, "
                                    f"ridge {pk['ridge_flops_per_byte']:.0f} FLOP/byte"),
                 ("Launch / sync cost", f"{pk['op_launch_us']:.1f} $\\mu$s per op, {pk['sync_roundtrip_us']:.0f} $\\mu$s "
                                        "per GPU$\\to$CPU sync")]
    rows += [("Software", f"Python {hw.get('python')}, PyTorch {hw.get('torch')}, CUDA {hw.get('cuda')}, "
                          f"transformers {hw.get('transformers')}"),
             ("Base model", f"{bm.get('repo', '?')} @ {str(bm.get('revision', '?'))[:7]}, bf16, frozen")]
    hv = f", {hi['head_vocab']:,}-token head vocabulary" if hi.get("head_vocab") else ""
    lay = f", reads layers {'/'.join(map(str, hi['extra_layers']))} + last" if hi.get("extra_layers") else ""
    rows.append(("Draft heads", f"{hi.get('variant', '?')}: {hi.get('num_heads', '?')} heads{hv}{lay}"
                 + (", fused" if hi.get("fused") else "")))
    rows += [("Engine", "preallocated KV cache, GQA-folded attention from batch 8, per-row acceptance"),
             ("Workload", f"4 prompt groups, clean answers 8--{a.get('max_new', 128)} tokens; batch "
                          f"{'/'.join(map(str, a.get('batch_sizes', [])))}; $k$ = {min(a.get('ks', [0]))}--"
                          f"{max(a.get('ks', [0]))}; cost table at a {a.get('context')}-token context")]
    lines = [r"\begin{tabular}{ll}", r"\hline"] + [f"{k} & {v.replace('_', r'\_')} \\\\" for k, v in rows] \
        + [r"\hline", r"\end{tabular}"]
    with open(os.path.join(out, "tab_config.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"  wrote {os.path.join(out, 'tab_config.tex')}")


# ------------------------------------------------------------------ step 4: controller
CTRL_NAMES = {"fixed_0": "Plain decoding ($k{=}0$)", "fixed_1": "Fixed $k{=}1$", "fixed_2": "Fixed $k{=}2$",
              "fixed_3": "Fixed $k{=}3$", "fixed_4": "Fixed $k{=}4$", "oracle": "Oracle (best fixed $k$, hindsight)",
              "accept_only": "Acceptance-only rule", "lookup_batch": "Lookup by batch size",
              "lookup_group": "Lookup by group + batch", "adaptive": "Adaptive (proposed)"}
# figure series: categorical slots in fixed order; the oracle is a reference line, not a series colour
CTRL_SERIES = [("adaptive", "Adaptive (proposed)", SLOTS[0]), ("accept_only", "Acceptance-only", SLOTS[1]),
               ("lookup_batch", "Lookup by batch", SLOTS[2])]
CTRL_SERIES_NAMES = [m for m, _, _ in CTRL_SERIES]


def series_style(m, c):
    """Adaptive: line + filled markers. Lookup by batch often picks the same k as adaptive, so it is drawn as
    open squares on top (visible where the two coincide). Acceptance-only: thin line + small markers."""
    if m == "lookup_batch":
        return dict(color=c, lw=0, marker="s", ms=5.2, markerfacecolor="none", markeredgecolor=c,
                    markeredgewidth=0.9, zorder=4)
    return dict(color=c, lw=1.1 if m == "adaptive" else 0.9, marker="o", ms=3.4 if m == "adaptive" else 2.6,
                markeredgecolor="white", markeredgewidth=0.6, zorder=3 if m == "adaptive" else 2)


def ctrl_cells(rows):
    """{(group, batch): {method: row}} for the cells that ran, plus the oracle (best fixed k) per cell."""
    cells = {}
    for r in rows:
        if r.get("status") == "ok":
            cells.setdefault((r["group"], r["batch"]), {})[r["method"]] = r
    for d in cells.values():
        fixed = [m for m in d if m.startswith("fixed_")]
        if fixed:
            best = max(fixed, key=lambda m: d[m]["speedup"])
            d["oracle"] = dict(d[best], method="oracle", pct_oracle=1.0, oracle_k=int(best.split("_")[1]))
    return cells


def fig_controller(plt, rows, out):
    cells = ctrl_cells(rows)
    groups = [g for g in GROUP_NAMES if any(c[0] == g and "adaptive" in d for c, d in cells.items())]
    if not groups:
        print("  controller: needs controller_bench.csv (bench_controller.py)")
        return
    fig, axes = plt.subplots(1, len(groups), figsize=(7.1, 1.8), sharey=True, squeeze=False)
    axes = axes[0]
    xt = sorted({B for (_, B) in cells})
    for ax, g in zip(axes, groups):
        bs = sorted(B for (gg, B) in cells if gg == g)
        ax.axhline(1.0, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=0)
        orc = [cells[(g, B)]["oracle"]["speedup"] for B in bs]
        # the oracle as a wide light band behind the series: where a method sits on it, it matches the oracle
        ax.plot(bs, orc, color="#d2d2d2", lw=4.2, solid_capstyle="round", zorder=1, label="Oracle (best fixed k)")
        for B, o in zip(bs, orc):  # the oracle's k above each point
            ax.annotate(f"k={cells[(g, B)]['oracle']['oracle_k']}", xy=(B, o), xytext=(0, 3.5),
                        textcoords="offset points", fontsize=5.4, color=INK2, ha="center", va="bottom")
        for m, name, c in CTRL_SERIES:
            pts = [(B, cells[(g, B)][m]) for B in bs if m in cells[(g, B)]]
            if not pts:
                continue
            ys = [r["speedup"] for _, r in pts]
            ax.plot([B for B, _ in pts], ys, label=name, **series_style(m, c))
            if m == "adaptive":
                for B, r in pts:
                    if r.get("ci_lo") not in ("", None):
                        ax.plot([B, B], [r["ci_lo"], r["ci_hi"]], color=c, lw=0.8, zorder=3)
        ax.set_title(GROUP_NAMES[g], fontsize=7.5, color=INK)
        ax.set_xscale("log", base=2)
        ax.set_xticks(xt)
        ax.set_xticklabels([str(x) for x in xt])
        ax.set_xlim(min(xt) / 1.5, max(xt) * 1.5)
        ax.set_xlabel("Batch size")
    axes[0].set_ylabel("Speedup over plain (×)")
    lo = min(min(r["speedup"] for m, r in d.items() if m in ("adaptive", "accept_only", "lookup_batch", "oracle"))
             for d in cells.values())
    hi = max([d["oracle"]["speedup"] for d in cells.values()] +
             [float(d["adaptive"]["ci_hi"]) for d in cells.values() if d.get("adaptive", {}).get("ci_hi") not in ("", None)])
    axes[0].set_ylim(min(0.9, lo - 0.05), hi * 1.06)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.98), fontsize=6.5, handlelength=1.6,
               columnspacing=1.2)
    fig.tight_layout(w_pad=0.6)
    save(fig, out, "fig_controller")
    plt.close(fig)


def _gm(xs):
    import math
    xs = [x for x in xs if isinstance(x, (int, float)) and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def tab_controller(rows, out):
    cells = ctrl_cells(rows)
    if not cells:
        return
    order = ["fixed_0", "fixed_1", "fixed_2", "fixed_3", "fixed_4", "oracle", "accept_only", "lookup_batch",
             "lookup_group", "adaptive"]
    lines = [r"\begin{tabular}{lrrrrrrrr}", r"\hline",
             r"Method & Speedup & Worst & \% orac. & Mean $k$ & Tok/pass & Hit & Work eff. & $\mu$s/dec. \\",
             r"\hline"]
    for m in order:
        rr = [d[m] for d in cells.values() if m in d]
        if len(rr) < len(cells):
            continue
        gm, worst, po = _gm([r["speedup"] for r in rr]), min(r["speedup"] for r in rr), _gm([r["pct_oracle"] for r in rr])
        mean_k = sum(r["oracle_k" if m == "oracle" else "mean_k"] for r in rr) / len(rr)
        us = f"{sum(r['overhead_us'] for r in rr) / len(rr):.1f}" if m in CTRL_SERIES_NAMES + ["lookup_group"] else "--"
        tpp = sum(r.get("tok_per_pass", 1) for r in rr) / len(rr)
        hits = [r["hit_rate"] for r in rr if r.get("hit_rate") not in ("", None)]
        hit = f"{100 * sum(hits) / len(hits):.0f}\\%" if hits else "--"
        eff = f"{100 * sum(r.get('work_eff', 1) for r in rr) / len(rr):.0f}\\%"
        name = CTRL_NAMES[m].replace("Oracle (best fixed $k$, hindsight)", "Oracle (hindsight)")
        if m == "adaptive":
            name = r"\textbf{" + name + "}"
        lines.append(f"{name} & {gm:.2f}$\\times$ & {worst:.2f}$\\times$ & {po * 100:.1f} & {mean_k:.2f} & "
                     f"{tpp:.2f} & {hit} & {eff} & {us} \\\\")
        if m in ("fixed_4", "oracle"):
            lines.append(r"\hline")
    lines += [r"\hline", r"\end{tabular}"]
    n_g = len({g for g, _ in cells})
    n_b = len({b for _, b in cells})
    with open(os.path.join(out, "tab_controller.tex"), "w") as fh:
        fh.write(f"% draft-length methods over {len(cells)} cells ({n_g} prompt groups x {n_b} batch sizes), same prompts;\n"
                 "% Speedup = geometric mean over cells of end-to-end time of plain decoding / method; Worst = lowest cell;\n"
                 "% % orac. = oracle time / method time (geo. mean); Tok/pass = tokens per pass per running row; Hit =\n"
                 "% accepted / drafted; Work eff. = output tokens / token positions computed, B x (k+1) per pass (means\n"
                 "% over cells); us/dec. = controller CPU time per decision\n" + "\n".join(lines) + "\n")
    print(f"  wrote {os.path.join(out, 'tab_controller.tex')}")


def common_groups(cells):
    """The prompt groups that ran at every batch size (long-prompt groups do not fit at the largest batch)."""
    bs = {b for _, b in cells}
    return sorted(g for g in {g for g, _ in cells} if all((g, b) in cells for b in bs))


def eff_by_batch(cells, m, key):
    """Mean of one efficiency column per batch size, over the groups that ran at every batch size, so every point
    averages the same mix of prompts."""
    out, gs = {}, set(common_groups(cells))
    for B in sorted({b for _, b in cells}):
        vs = [d[m][key] for (g, b), d in cells.items()
              if b == B and g in gs and m in d and d[m].get(key) not in ("", None)]
        if vs:
            out[B] = sum(vs) / len(vs)
    return out


def fig_controller_eff(plt, rows, out):
    """The heads vs the GPU: tokens per pass (how much the heads deliver) and work efficiency (how much of the
    GPU's computed positions become output), per batch size, mean over the prompt groups."""
    cells = ctrl_cells(rows)
    if not cells or not any("work_eff" in d.get("adaptive", {}) for d in cells.values()):
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.45, 1.75))
    xt = sorted({b for _, b in cells})
    for ax, key, lab in ((a1, "tok_per_pass", "Tokens per pass"), (a2, "work_eff", "Work efficiency (%)")):
        scale = 100 if key == "work_eff" else 1
        o = eff_by_batch(cells, "oracle", key)
        ax.plot(list(o), [v * scale for v in o.values()], color="#d2d2d2", lw=4.2, solid_capstyle="round", zorder=1,
                label="Oracle (best fixed k)")
        for m, name, c in CTRL_SERIES:
            v = eff_by_batch(cells, m, key)
            ax.plot(list(v), [x * scale for x in v.values()], label=name, **series_style(m, c))
        ax.set_xscale("log", base=2)
        ax.set_xticks(xt)
        ax.set_xticklabels([str(x) for x in xt])
        ax.set_xlim(min(xt) / 1.5, max(xt) * 1.5)
        ax.set_xlabel("Batch size")
        ax.set_ylabel(lab)
    a2.set_ylim(0, 105)
    h, lab = a1.get_legend_handles_labels()
    fig.legend(h, lab, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.97), fontsize=6.3, handlelength=1.6,
               columnspacing=1.0)
    fig.tight_layout(w_pad=1.0)
    print(f"  fig_controller_eff: mean over {', '.join(common_groups(cells))} (the groups that fit at every batch size)")
    save(fig, out, "fig_controller_eff")
    plt.close(fig)


def tab_efficiency(rows, out):
    """The three strategies (and the oracle) at the smallest and the largest batch size: what the heads deliver,
    how much of the GPU's work becomes output, and how fast it is."""
    cells = ctrl_cells(rows)
    if not cells or not any("work_eff" in d.get("adaptive", {}) for d in cells.values()):
        return
    bs = sorted({b for _, b in cells})
    lo, hi = bs[0], bs[-1]
    lines = [r"\begin{tabular}{lrrrrrr}", r"\hline",
             rf"& \multicolumn{{3}}{{c}}{{$B={lo}$}} & \multicolumn{{3}}{{c}}{{$B={hi}$}} \\",
             r"Strategy & Tok/pass & Work eff. & Speedup & Tok/pass & Work eff. & Speedup \\", r"\hline"]
    names = {"oracle": "Oracle (hindsight)", "accept_only": "Acceptance-only (heads)",
             "lookup_batch": "Lookup by batch (GPU)", "adaptive": r"\textbf{Adaptive (both)}"}
    for m in ("accept_only", "lookup_batch", "adaptive", "oracle"):
        cell = []
        for B in (lo, hi):
            tpp, eff = eff_by_batch(cells, m, "tok_per_pass").get(B), eff_by_batch(cells, m, "work_eff").get(B)
            sp = _gm([d[m]["speedup"] for (g, b), d in cells.items() if b == B and m in d and g in common_groups(cells)])
            cell += ["--" if tpp is None else f"{tpp:.2f}", "--" if eff is None else f"{100 * eff:.0f}\\%",
                     "--" if sp is None else f"{sp:.2f}$\\times$"]
        lines.append(f"{names[m]} & " + " & ".join(cell) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    with open(os.path.join(out, "tab_efficiency.tex"), "w") as fh:
        gs = ", ".join(GROUP_NAMES.get(g, g) for g in common_groups(cells))
        fh.write(f"% groups that fit at every batch size: {gs}\n"
                 "% heads vs GPU per strategy: Tok/pass = tokens per pass per running row (mean over groups); Work eff. =\n"
                 "% output tokens / token positions computed (B x (k+1) per pass, finished rows included); Speedup =\n"
                 "% geometric mean over groups vs plain decoding\n" + "\n".join(lines) + "\n")
    print(f"  wrote {os.path.join(out, 'tab_efficiency.tex')}")


# ------------------------------------------------------------------ step 5: serving
# configuration -> (label, colour, line style, marker): the colour names the draft policy, the line style the scheduler
SERVE_CFG = [("static", "fixed_0", "Static, plain", INK2, (0, (3, 2)), "o"),
             ("static", "adaptive", "Static, adaptive", SLOTS[0], (0, (3, 2)), "o"),
             ("continuous", "fixed_0", "Continuous, plain", INK2, "-", "o"),
             ("continuous", "fixed_3", "Continuous, fixed k=3", SLOTS[3], "-", "o"),
             ("continuous", "lookup_batch", "Continuous, lookup", SLOTS[2], "-", "s"),
             ("continuous", "adaptive", "Continuous, adaptive (proposed)", SLOTS[0], "-", "o")]
REGIME_NAMES = {"short": "Short prompts", "long": "Long prompts"}


def serve_mean(rows, regime, users, sched, pol, key):
    v = [r[key] for r in rows if r["regime"] == regime and r["users"] == users and r["sched"] == sched
         and r["policy"] == pol and r.get("status") == "ok" and isinstance(r.get(key), (int, float))]
    return sum(v) / len(v) if v else None


def plain_log_ticks(ax):
    """Log-scale y axis labelled with plain numbers (0.5, 1, 2, 5 ...) instead of powers of ten."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def fig_serving(plt, rows, out):
    """Throughput and p99 latency against the number of users, per prompt regime."""
    rows = [r for r in rows if r.get("kind", "sweep") == "sweep"]
    regimes = [g for g in REGIME_NAMES if any(r["regime"] == g for r in rows)] + \
        [g for g in dict.fromkeys(r["regime"] for r in rows) if g not in REGIME_NAMES]
    if not regimes:
        return
    fig, axes = plt.subplots(1, 2 * len(regimes), figsize=(7.1, 1.95), squeeze=False)
    axes = axes[0]
    for i, g in enumerate(regimes):
        us = sorted({r["users"] for r in rows if r["regime"] == g})
        for j, (key, lab) in enumerate((("tok_s", "Throughput (tokens/s)"), ("lat_p99", "p99 latency (s)"))):
            ax = axes[2 * i + j]
            for sched, pol, name, c, ls, mk in SERVE_CFG:
                pts = [(u, serve_mean(rows, g, u, sched, pol, key)) for u in us]
                pts = [(u, v) for u, v in pts if v is not None]
                if not pts:
                    continue
                ad = pol == "adaptive" and sched == "continuous"
                ax.plot([u for u, _ in pts], [v for _, v in pts], color=c, ls=ls, lw=1.2 if ad else 0.9, marker=mk,
                        ms=3.4 if ad else 2.6, markeredgecolor="white" if mk == "o" else c,
                        markerfacecolor=c if mk == "o" else "none", markeredgewidth=0.6, label=name,
                        zorder=3 if ad else 2)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            plain_log_ticks(ax)
            ax.set_xticks(us)
            ax.set_xticklabels([str(u) for u in us])
            ax.set_xlim(min(us) / 1.5, max(us) * 1.5)
            ax.set_xlabel("Users (concurrency)")
            ax.set_ylabel(lab)
            ax.set_title(f"{REGIME_NAMES.get(g, g)}", fontsize=7.5, color=INK)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 0.97), fontsize=6.0, handlelength=2.2,
               columnspacing=1.0)
    fig.tight_layout(w_pad=0.5)
    save(fig, out, "fig_serving")
    plt.close(fig)


def fig_ramp(plt, steps, reqs, out, window=None, height=3.3):
    """Users join and leave: active requests, the draft length each policy chose, and latency, over time."""
    if not steps:
        return
    pols = list(dict.fromkeys(s["policy"] for s in steps))
    T = max(s["t"] for s in steps)
    window = window or max(T / 20, 1e-3)
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(3.45, height), sharex=True,
                                     gridspec_kw=dict(height_ratios=[1.1, 0.9, 1.1]))
    col = {"fixed_0": INK2, "fixed_3": SLOTS[3], "adaptive": SLOTS[0], "lookup_batch": SLOTS[2]}
    name = {"fixed_0": "Plain (k=0)", "fixed_3": "Fixed k=3", "adaptive": "Adaptive (proposed)", "lookup_batch": "Lookup"}
    ref = "adaptive" if "adaptive" in pols else pols[-1]
    dsteps = [s for s in steps if s["policy"] == ref and s["kind"] == "decode"]
    fine = window / 4  # time-weighted means per short bin: the per-step counts flicker as requests come and go
    xs, act, tot = [], [], []
    for b in range(int(T / fine) + 1):
        ss = [s for s in dsteps if b * fine <= s["t"] < (b + 1) * fine]
        w = sum(s["ms"] for s in ss)
        if w:
            xs.append((b + 0.5) * fine)
            act.append(sum(s["n"] * s["ms"] for s in ss) / w)
            tot.append(sum((s["n"] + s["waiting"]) * s["ms"] for s in ss) / w)
    a1.plot(xs, act, color=INK, lw=0.9, label="in the running batch")
    a1.plot(xs, tot, color=INK2, lw=0.7, ls=(0, (2, 1.5)), label="+ waiting for a free row")
    a1.set_ylim(bottom=0)
    a1.set_ylabel("Requests")
    a1.legend(loc="upper left", fontsize=5.8, frameon=False)
    for p in pols:
        ds = [s for s in steps if s["policy"] == p and s["kind"] == "decode"]
        if ds:
            a2.step([s["t"] for s in ds], [s["k"] for s in ds], where="post", color=col.get(p, INK), lw=1.1 if p == "adaptive" else 0.8,
                    label=name.get(p, p))
    a2.set_ylabel("Draft length k" if height >= 3 else "Draft k")  # short labels when the panels are short
    a2.set_yticks(range(0, 5))
    a2.set_ylim(-0.3, 4.3)
    nb = int(T / window) + 1
    for p in pols:
        rr = [r for r in reqs if r["policy"] == p]
        xs, ys = [], []
        for b in range(nb):
            lat = sorted(r["t_recv"] - r["t_send"] for r in rr if b * window <= r["t_send"] < (b + 1) * window)
            if lat:
                xs.append((b + 0.5) * window)
                ys.append(lat[len(lat) // 2])
        a3.plot(xs, ys, color=col.get(p, INK), lw=1.1 if p == "adaptive" else 0.8, marker="o", ms=2.2,
                markeredgewidth=0, label=name.get(p, p))
    a3.set_ylabel("Median latency (s)" if height >= 3 else "p50 latency (s)")
    a3.set_xlabel("Time (s)")
    a3.set_ylim(bottom=0)
    h, lab = a3.get_legend_handles_labels()
    fig.legend(h, lab, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.975), fontsize=6.0, handlelength=1.6,
               columnspacing=1.0)
    fig.tight_layout(h_pad=0.4)
    save(fig, out, "fig_ramp")
    plt.close(fig)


def tab_serving(rows, out):
    """Throughput relative to static batching with plain decoding, and p99 latency, at the fewest and most users."""
    rows = [r for r in rows if r.get("kind", "sweep") == "sweep" and r.get("status") == "ok"]
    regimes = [g for g in REGIME_NAMES if any(r["regime"] == g for r in rows)]
    if not regimes:
        return
    cols = []
    for g in regimes:
        us = sorted({r["users"] for r in rows if r["regime"] == g})
        cols += [(g, us[0]), (g, us[-1])] if len(us) > 1 else [(g, us[0])]
    lines = [r"\begin{tabular}{l" + "rr" * len(cols) + "}", r"\hline",
             "& " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{REGIME_NAMES[g].split()[0]}, {u} user{'s' if u > 1 else ''}}}"
                               for g, u in cols) + r" \\",
             "Configuration & " + " & ".join(r"Thr. & p99 (s)" for _ in cols) + r" \\", r"\hline"]
    for sched, pol, name, *_ in SERVE_CFG:
        cells = []
        for g, u in cols:
            base = serve_mean(rows, g, u, "static", "fixed_0", "tok_s")
            t = serve_mean(rows, g, u, sched, pol, "tok_s")
            p99 = serve_mean(rows, g, u, sched, pol, "lat_p99")
            cells += ["--" if t is None or not base else f"{t / base:.2f}$\\times$", "--" if p99 is None else f"{p99:.2f}"]
        if all(c == "--" for c in cells):
            continue
        nm = name.replace("k=3", "$k{=}3$")
        if pol == "adaptive" and sched == "continuous":
            nm = r"\textbf{" + nm + "}"
        lines.append(nm + " & " + " & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    with open(os.path.join(out, "tab_serving.tex"), "w") as fh:
        fh.write("% Thr. = output tokens/s relative to static batching with plain decoding, same users and requests (mean\n"
                 "% over repeats); p99 = 99th-percentile request latency, client send to client receive\n"
                 + "\n".join(lines) + "\n")
    print(f"  wrote {os.path.join(out, 'tab_serving.tex')}")


def tab_serving_eff(rows, out):
    """Where the GPU's work goes, at the most users of each regime."""
    rows = [r for r in rows if r.get("kind", "sweep") == "sweep" and r.get("status") == "ok"]
    regimes = [g for g in REGIME_NAMES if any(r["regime"] == g for r in rows)]
    if not regimes:
        return
    lines = [r"\begin{tabular}{lrrrrrr}", r"\hline",
             r"Configuration & Active & $k$ & Tok/row-step & Work eff. & Attn.\ eff. & GPU busy \\", r"\hline"]
    for g in regimes:
        u = max(r["users"] for r in rows if r["regime"] == g)
        lines.append(rf"\multicolumn{{7}}{{l}}{{\emph{{{REGIME_NAMES[g]}, {u} users}}}} \\")
        for sched, pol, name, *_ in SERVE_CFG:
            v = {k: serve_mean(rows, g, u, sched, pol, k) for k in ("mean_active", "mean_k", "tok_per_row_step",
                                                                     "work_eff", "attn_eff", "gpu_busy")}
            if v["mean_active"] is None:
                continue
            f = lambda x, fmt: "--" if x is None else fmt.format(x)
            nm = name.replace("k=3", "$k{=}3$")
            lines.append(f"{nm} & {f(v['mean_active'], '{:.1f}')} & {f(v['mean_k'], '{:.2f}')} & "
                         f"{f(v['tok_per_row_step'], '{:.2f}')} & {f(v['work_eff'] and 100 * v['work_eff'], '{:.0f}')}\\% & "
                         f"{f(v['attn_eff'] and 100 * v['attn_eff'], '{:.0f}')}{'' if v['attn_eff'] is None else chr(92) + '%'} & "
                         f"{f(v['gpu_busy'] and 100 * v['gpu_busy'], '{:.0f}')}\\%" + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    with open(os.path.join(out, "tab_serving_eff.tex"), "w") as fh:
        fh.write("% Active = mean requests in the running batch; Tok/row-step = output tokens per request per step;\n"
                 "% Work eff. = output tokens / token positions computed (finished rows of a static batch included);\n"
                 "% Attn. eff. = cache columns each row needs / columns read (continuous batching: one view per step);\n"
                 "% GPU busy = share of wall time the server was computing\n" + "\n".join(lines) + "\n")
    print(f"  wrote {os.path.join(out, 'tab_serving_eff.tex')}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/hpc")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--tables", default="tables")
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 16, 64], help="batch sizes shown in fig_gains")
    ap.add_argument("--controller", default="results/controller", help="bench_controller.py results (step 4)")
    ap.add_argument("--serving", default="results/serving", help="serve_bench.py results (step 5)")
    ap.add_argument("--ramp_height", type=float, default=3.3, help="height of fig_ramp in inches (2.3 in the paper)")
    ap.add_argument("--roofline_height", type=float, default=2.45, help="height of fig_roofline in inches (as in the paper)")
    args = ap.parse_args(argv)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("plot_hpc.py needs matplotlib: pip install matplotlib")
    style(plt)
    os.makedirs(args.figures, exist_ok=True)
    os.makedirs(args.tables, exist_ok=True)
    R = lambda name: read_csv(os.path.join(args.results, name))
    peaks = None
    if os.path.exists(os.path.join(args.results, "gpu_peaks.json")):
        with open(os.path.join(args.results, "gpu_peaks.json")) as fh:
            peaks = json.load(fh)
    sweep = R("sweep.csv")
    fig_roofline(plt, R("cost_table.csv"), peaks, args.figures, R("ablation.csv"), height=args.roofline_height)
    fig_gains(plt, sweep, args.figures, args.batch)
    fig_speedup(plt, sweep, args.figures)
    fig_breakdown(plt, R("breakdown.csv"), args.figures)
    tab_ablation(R("ablation.csv"), args.tables)
    tab_sweep(sweep, args.tables)
    tab_breakdown(R("breakdown.csv"), args.tables)
    meta = {}
    if os.path.exists(os.path.join(args.results, "hpc_meta.json")):
        with open(os.path.join(args.results, "hpc_meta.json")) as fh:
            meta = json.load(fh)
    tab_config(meta, args.tables)
    ctrl = read_csv(os.path.join(args.controller, "controller_bench.csv"))
    if ctrl:
        fig_controller(plt, ctrl, args.figures)
        fig_controller_eff(plt, ctrl, args.figures)
        tab_controller(ctrl, args.tables)
        tab_efficiency(ctrl, args.tables)
    serve = read_csv(os.path.join(args.serving, "runs.csv"))
    if serve:
        fig_serving(plt, serve, args.figures)
        tab_serving(serve, args.tables)
        tab_serving_eff(serve, args.tables)
    ramp_steps = read_csv(os.path.join(args.serving, "ramp_steps.csv"))
    if ramp_steps:
        fig_ramp(plt, ramp_steps, read_csv(os.path.join(args.serving, "ramp_requests.csv")), args.figures,
                 height=args.ramp_height)


if __name__ == "__main__":
    main()
