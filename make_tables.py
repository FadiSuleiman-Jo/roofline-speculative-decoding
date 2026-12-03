#!/usr/bin/env python3
"""Writes the LaTeX bodies of the paper's Tables 1 and 3-6 from the raw results in results/.
Standard library only. Table 2 (the sampler tests) is written by hand from results/decoder/decoder_tests.log.

    python make_tables.py                 # -> tables/paper/
    python make_tables.py --out somewhere

Inputs (all under results/):
  hpc/gpu_peaks.json, hpc/cost_table.csv,
  hpc/ablation.csv, hpc/sweep.csv              hpc_bench.py
  controller/controller_bench.csv              bench_controller.py
  serving_v2/runs.csv                          serve_bench.py
  training/training_cost.json                  train_heads.py
"""
import csv
import json
import math
import argparse
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS, OUT = os.path.join(HERE, "results"), os.path.join(HERE, "tables", "paper")
SOURCES = {"gpu_peaks.json": "hpc/gpu_peaks.json", "cost_table.csv": "hpc/cost_table.csv",
           "ablation.csv": "hpc/ablation.csv", "sweep.csv": "hpc/sweep.csv",
           "controller_bench.csv": "controller/controller_bench.csv", "serving_runs.csv": "serving_v2/runs.csv",
           "training_cost.json": "training/training_cost.json"}


def src(name):
    return os.path.join(RESULTS, SOURCES[name])


def rows(name):
    with open(src(name)) as fh:
        return list(csv.DictReader(fh))


def gm(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def H(*lines, align="c"):
    """Bold header cell; several arguments make a multi-line header (IEEE Access style)."""
    if len(lines) == 1:
        return rf"\textbf{{{lines[0]}}}"
    return rf"\makecell[{align}]{{" + r"\\".join(rf"\textbf{{{x}}}" for x in lines) + "}"


def write(name, lines):
    with open(os.path.join(OUT, name), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", name)


# ---------------------------------------------------------------- Table 1: configuration
def tab_config():
    p = json.load(open(src("gpu_peaks.json")))
    t = json.load(open(src("training_cost.json")))
    hw = t["hardware"]
    L = [r"\begin{tabular}{@{}l@{\hspace{6pt}}>{\raggedright\arraybackslash}p{0.74\columnwidth}@{}}", r"\toprule",
         rf"{H('Component')} & {H('Configuration')} \\", r"\midrule",
         rf"GPU & NVIDIA RTX 3060 ({hw['vram_gib']:.0f}\,GB) under WSL2; PyTorch capped at 10.46\,GiB \\",
         rf"Software & PyTorch {hw['torch'].split('+')[0]}, CUDA {hw['cuda']}, Transformers {hw['transformers']} \\",
         r"Model & Qwen3-1.7B-Base @ \texttt{ea980cb}, frozen, bf16; 28 blocks, 16/8 query/KV heads, 112\,KiB KV cache per token \\",
         r"Heads & 4 MTP heads (KL to the base model; blocks 9, 18, 28), 29.4M parameters (59\,MB in bf16), 49{,}280-token vocabulary \\",
         rf"Training & FineWeb-Edu (sample-10BT) with the WikiText-103 and GSM8K training splits; "
         rf"{t['tokens'] / 1e6:.1f}M tokens, {t['train_hours']:.2f}\,h for 5 variants, {t['peak_mem_gib']:.1f}\,GiB peak \\",
         r"Workload & WikiText-103, GSM8K, MMLU-Pro, SuperGPQA; reference answer lengths (8--128 tokens), greedy \\",
         r"\bottomrule", r"\end{tabular}"]
    write("tab_config.tex", L)


# ---------------------------------------------------------------- Table 3: engine ablation
def tab_ablation():
    a = rows("ablation.csv")
    get = lambda cfg, B, case: next((float(r["pass_ms"]) for r in a if r["config"] == cfg and r["batch"] == str(B)
                                     and r["case"] == case), None)
    cfgs = [("hf_sdpa", "Hugging Face (\\texttt{DynamicCache}, SDPA)"), ("hf_fold", "+ GQA folding"),
            ("slot_sdpa", "Preallocated cache only"), ("slot_fold", "Folding + preallocated cache"),
            ("slot_fold_fused", "\\textbf{+ fused heads (final)}")]
    cols = [(1, "plain"), (64, "plain"), (64, "plain_padded"), (64, "spec_k3")]
    f = lambda v: "--" if v is None else f"{v:.1f}"
    L = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         rf"{H('Configuration')} & {H(r'$\boldsymbol{B{=}1}$')} & {H(r'$\boldsymbol{B{=}64}$')} & "
         rf"{H(r'$\boldsymbol{B{=}64}$', 'padded')} & {H(r'$\boldsymbol{B{=}64}$', r'$\boldsymbol{k{=}3}$')} \\", r"\midrule"]
    for cfg, name in cfgs:
        L.append(f"{name} & " + " & ".join(f(get(cfg, B, c)) for B, c in cols) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_ablation.tex", L)


# ---------------------------------------------------------------- Table 4: draft-length methods (tab_efficiency is no longer used in the paper)
def ctrl_cells():
    cells = {}
    for r in rows("controller_bench.csv"):
        if r["status"] != "ok":
            continue
        for k in ("speedup", "pct_oracle", "tok_per_pass", "work_eff", "hit_rate", "mean_k"):
            r[k] = float(r[k]) if r.get(k) not in ("", None) else None
        cells.setdefault((r["group"], int(r["batch"])), {})[r["method"]] = r
    for d in cells.values():
        best = max((m for m in d if m.startswith("fixed_")), key=lambda m: d[m]["speedup"])
        d["oracle"] = dict(d[best], pct_oracle=1.0, oracle_k=int(best.split("_")[1]))
    return cells


def tab_controller():
    cells = ctrl_cells()
    names = [("fixed_0", "Plain decoding ($k{=}0$)"), ("fixed_1", "Fixed $k{=}1$"), ("fixed_2", "Fixed $k{=}2$"),
             ("fixed_3", "Fixed $k{=}3$"), ("fixed_4", "Fixed $k{=}4$"), ("oracle", "Oracle (hindsight)"),
             ("accept_only", "Acceptance-only rule"), ("lookup_batch", "Lookup by batch"),
             ("lookup_group", "Lookup by group+batch$^\\dagger$"), ("adaptive", "\\textbf{Adaptive (proposed)}")]
    L = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
         rf"{H('Method')} & {H('Speedup')} & {H('Worst')} & {H('\\% of', 'oracle')} & {H('Tok/', 'pass')} & {H('Hit')} & "
         rf"{H('Work', 'eff.')} \\", r"\midrule"]
    for m, name in names:
        rr = [d[m] for d in cells.values() if m in d]
        hits = [r["hit_rate"] for r in rr if r["hit_rate"] is not None]
        sp, worst, po = gm([r["speedup"] for r in rr]), min(r["speedup"] for r in rr), gm([r["pct_oracle"] for r in rr])
        tpp = sum(r["tok_per_pass"] for r in rr) / len(rr)
        eff = sum(r["work_eff"] for r in rr) / len(rr)
        hit = f"{100 * sum(hits) / len(hits):.0f}\\%" if hits else "--"
        L.append(f"{name} & {sp:.2f}$\\times$ & {worst:.2f}$\\times$ & {100 * po:.1f} & {tpp:.2f} & {hit} & "
                 f"{100 * eff:.0f}\\% \\\\")
        if m in ("fixed_4", "oracle", "lookup_group"):
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_controller.tex", L)


def tab_efficiency():
    cells = ctrl_cells()
    bs = sorted({b for _, b in cells})
    common = sorted(g for g in {g for g, _ in cells} if all((g, b) in cells for b in bs))
    lo, hi = bs[0], bs[-1]
    L = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
         rf"& \multicolumn{{3}}{{c}}{{\textbf{{Batch {lo}}}}} & \multicolumn{{3}}{{c}}{{\textbf{{Batch {hi}}}}} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         rf"{H('Strategy')} & {H('Tok/', 'pass')} & {H('Eff.')} & {H('Speed-', 'up')} & {H('Tok/', 'pass')} & {H('Eff.')} & "
         rf"{H('Speed-', 'up')} \\", r"\midrule"]
    for m, name in (("accept_only", "Acceptance-only"), ("lookup_batch", "Lookup by batch"),
                    ("adaptive", "\\textbf{Adaptive (proposed)}"), ("oracle", "Oracle")):
        c = []
        for B in (lo, hi):
            rr = [cells[(g, B)][m] for g in common]
            c += [f"{sum(r['tok_per_pass'] for r in rr) / len(rr):.2f}",
                  f"{100 * sum(r['work_eff'] for r in rr) / len(rr):.0f}\\%",
                  f"{gm([r['speedup'] for r in rr]):.2f}$\\times$"]
        L.append(f"{name} & " + " & ".join(c) + r" \\")
        if m == "adaptive":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_efficiency.tex", L)


# ---------------------------------------------------------------- Table 5: serving
def tab_serving():
    rs = [r for r in rows("serving_runs.csv") if r.get("kind", "sweep") == "sweep"]

    def m(reg, u, s, p, k):
        v = [float(r[k]) for r in rs if r["regime"] == reg and r["users"] == str(u) and r["sched"] == s
             and r["policy"] == p and r["status"] == "ok" and r[k] != ""]
        return sum(v) / len(v) if v else None

    cfgs = [("static", "fixed_0", "Static, plain"), ("static", "adaptive", "Static, adaptive"),
            ("continuous", "fixed_0", "Continuous, plain"), ("continuous", "fixed_3", "Continuous, fixed $k{=}3$"),
            ("continuous", "lookup_batch", "Continuous, lookup by batch"),
            ("continuous", "adaptive", "\\textbf{Continuous, adaptive (proposed)}")]
    users = [1, 4, 16, 64]
    uh = " & ".join(H(f"$\\boldsymbol{{U{{=}}{u}}}$") for u in users)
    L = [r"\begin{tabular}{@{}lcccccccccccc@{}}", r"\toprule",
         r"& \multicolumn{5}{c}{\textbf{Short prompts (WikiText-103, GSM8K)}} && "
         r"\multicolumn{5}{c}{\textbf{Long prompts (MMLU-Pro, SuperGPQA)}} \\",
         r"\cmidrule(lr){2-6}\cmidrule(lr){8-12}",
         r"& \multicolumn{4}{c}{\textbf{Throughput (tokens/s)}} & \textbf{p99 (s)} && "
         r"\multicolumn{4}{c}{\textbf{Throughput (tokens/s)}} & \textbf{p99 (s)} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-6}\cmidrule(lr){8-11}\cmidrule(lr){12-12}",
         f"{H('Configuration')} & {uh} & {H(r'$\boldsymbol{U{=}64}$')} && {uh} & {H(r'$\boldsymbol{U{=}64}$')} \\\\",
         r"\midrule"]
    for s, p, name in cfgs:
        c = []
        for reg in ("short", "long"):
            for u in users:
                v = m(reg, u, s, p, "tok_s")
                c.append("OOM" if v is None else f"{v:.0f}")
            v = m(reg, 64, s, p, "lat_p99")
            c.append("OOM" if v is None else f"{v:.1f}")
            if reg == "short":
                c.append("")
        L.append(f"{name} & " + " & ".join(c) + r" \\")
        if p == "adaptive" and s == "static":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_serving.tex", L)


# ---------------------------------------------------------------- Table 6: from the baseline to the final system
def tab_ladder():
    """Each step measured against the step before it, in its own benchmark (short prompts: WikiText-103, GSM8K).
    Engine: plain decoding in static batches, Hugging Face's loop vs ours (hpc sweep, batch 1 and 64).
    Continuous batching and heads: the closed-loop load test at 1 and 64 users. Total: the product."""
    sw = [r for r in rows("sweep.csv") if r["status"] == "ok"]
    tok = lambda g, B, k: next(float(r["tok_s"]) for r in sw if r["group"] == g and r["batch"] == str(B) and r["k"] == k)
    engine = {u: gm([tok(g, u, "0") / tok(g, u, "hf") for g in ("wikitext", "gsm8k")]) for u in (1, 64)}
    rs = [r for r in rows("serving_runs.csv") if r.get("kind", "sweep") == "sweep" and r["status"] == "ok"
          and r["regime"] == "short"]
    tps = lambda u, s, p: (lambda v: sum(v) / len(v))([float(r["tok_s"]) for r in rs if r["users"] == str(u)
                                                         and r["sched"] == s and r["policy"] == p])
    cont = {u: tps(u, "continuous", "fixed_0") / tps(u, "static", "fixed_0") for u in (1, 64)}
    heads = {u: tps(u, "continuous", "adaptive") / tps(u, "continuous", "fixed_0") for u in (1, 64)}
    steps = [("Engine fixes (plain, static batch; vs.\\ Hugging Face)", engine),
             ("Continuous batching (plain; vs.\\ static)", cont),
             ("Adaptive heads (vs.\\ continuous plain)", heads)]
    f = lambda v: f"{v:.2f}$\\times$"
    L = [r"\begin{tabular}{@{}lcc@{}}", r"\toprule", rf"{H('Step')} & {H('1 user')} & {H('64 users')} \\", r"\midrule"]
    for name, d in steps:
        L.append(f"{name} & {f(d[1])} & {f(d[64])} \\\\")
    total = {u: engine[u] * cont[u] * heads[u] for u in (1, 64)}
    L += [r"\midrule", f"\\textbf{{Total}} (product) & \\textbf{{{f(total[1])}}} & \\textbf{{{f(total[64])}}} \\\\",
          r"\bottomrule", r"\end{tabular}"]
    write("tab_ladder.tex", L)


# ---------------------------------------------------------------- arithmetic intensity of one decoding step
def tab_intensity():
    """Optional (not in the paper; Fig. 2 shows the same points). Work W, minimum DRAM traffic Q, intensity I = W/Q, bound, step time and % of the roofline bound for
    representative steps (cost_table.csv, 512-token context, bf16), in the style of the roofline lecture."""
    cost = rows("cost_table.csv")
    ridge = json.load(open(src("gpu_peaks.json")))["ridge_flops_per_byte"]
    pick = [(1, 0), (1, 4), (16, 0), (16, 4), (64, 0), (64, 2), (64, 4)]
    L = [r"\begin{tabular}{@{}cccccccc@{}}", r"\toprule",
         rf"{H(r'$\boldsymbol{B}$')} & {H(r'$\boldsymbol{k}$')} & {H(r'$\boldsymbol{W}$', '(GFLOP)')} & "
         rf"{H(r'$\boldsymbol{Q}$', '(GB)')} & {H(r'$\boldsymbol{I}$', '(FLOP/B)')} & {H('Bound')} & "
         rf"{H(r'$\boldsymbol{T}$', '(ms)')} & {H(r'\% of', 'roof')} \\", r"\midrule"]
    prev = None
    for B, k in pick:
        r = next(x for x in cost if int(x["batch"]) == B and int(x["k"]) == k)
        I = float(r["intensity"])
        bound = "memory" if I < 0.98 * ridge else ("ridge" if I < 1.02 * ridge else "compute")
        if prev is not None and B != prev:
            L.append(r"\addlinespace[2pt]")
        prev = B
        L.append(f"{B} & {k} & {float(r['gflop']):.1f} & {float(r['mbytes']) / 1000:.2f} & {I:.1f} & {bound} & "
                 f"{float(r['full_pass_ms']):.1f} & {float(r['pct_of_roofline']):.0f}\\% \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_intensity.tex", L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=RESULTS)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    RESULTS, OUT = args.results, args.out
    os.makedirs(OUT, exist_ok=True)
    tab_config()
    tab_ablation()
    tab_controller()
    tab_efficiency()
    tab_serving()
    tab_ladder()
    tab_intensity()
