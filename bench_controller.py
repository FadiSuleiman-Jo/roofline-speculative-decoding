#!/usr/bin/env python3
"""Step 4b: the adaptive controller against fixed draft lengths, live, on the same prompts.

For every prompt group and batch size (1, 4, 16, 64), every method decodes the same prompts, each generating its
clean answer length, greedy. Methods run one after another on the same batch, so drift affects them equally.

  fixed_0 .. fixed_4   every fixed draft length (fixed_0 = our plain decoding, the reference)
  oracle               the fastest fixed k for that group and batch size, chosen afterwards (not a method)
  accept_only          k from an EMA of accepted drafts, ignoring cost
  lookup_batch         the best fixed k per batch size, from the offline simulation (sim_controller.py)
  lookup_group         the best fixed k per prompt group and batch size (needs the group label)
  adaptive             ours, settings from sim_controller.py (tuned on other prompts)

Reported: speedup over plain decoding (end to end and generation only), % of the oracle, bootstrap 95% confidence
intervals (batch 1: over the 16 prompts; batch 4: over the 4 batches; batch 16 and 64: over timing repeats of the
same batches, run in rotated method order), how many output tokens equal plain
decoding's (greedy; bfloat16 near-ties can flip a few), mean k, the controller's own CPU cost per decision, and
the speedup the replay simulator predicted for these prompts.

    python sim_controller.py        # first: tuning + controller_config.json
    python bench_controller.py      # ~40 min -> results/controller/

Also, per batch size, which method makes the best use of the heads (tokens per pass, draft hit rate), which makes
the best use of the GPU's work (work efficiency: the share of computed token positions that become output, with
the rest split into rejected drafts and finished rows), and which is fastest - they need not be the same method.

Writes results/controller/: controller_bench.csv, controller_jobs.csv, controller_efficiency.csv,
controller_bench.log, controller_meta.json
"""
import argparse
import csv
import json
import math
import os
import random
import traceback

import torch

import bench_baseline as bb
import controller as C
import fast_attention as FA
import hpc_bench as HB
import spec_decode as SD

WORK = ["row_passes", "accepted", "drafted", "slots", "idle_slots", "useful"]
METHODS = ["fixed_0", "fixed_1", "fixed_2", "fixed_3", "fixed_4", "accept_only", "lookup_batch", "lookup_group",
           "adaptive"]


def bootstrap_ratio(t_ref, t_m, n=5000, seed=0):
    """95% interval of sum(t_ref)/sum(t_m) when the jobs are resampled with replacement."""
    if len(t_ref) < 4:
        return None, None
    rng = random.Random(seed)
    idx = range(len(t_ref))
    vals = []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        vals.append(sum(t_ref[i] for i in s) / sum(t_m[i] for i in s))
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def agreement(tok, ref, lens):
    same = total = 0
    for b, n in enumerate(lens):
        same += int((tok[b, :n] == ref[b, :n]).sum())
        total += n
    return same, total


def work_counts(r, B, lens):
    """Where the GPU's work in the verification passes went, in token positions. Every pass computes B x (k+1)
    positions (finished rows of a static batch are still computed). Each position is one of: an output token
    (useful), a rejected draft (multi-head waste), a finished row's position (idle: batch waste), or the few
    tokens accepted past a row's length on its last pass."""
    acc = r.accepted
    if acc.numel() == 0:
        return dict(row_passes=0, accepted=0, drafted=0, slots=0, idle_slots=0, useful=0)
    ks = torch.tensor([int(k) for k in r.k_used], dtype=torch.long)
    live = acc >= 0
    n_live = live.sum(1)
    return dict(row_passes=int(live.sum()), accepted=int(acc.clamp_min(0).sum()), drafted=int((ks * n_live).sum()),
                slots=int((B * (ks + 1)).sum()), idle_slots=int(((B - n_live) * (ks + 1)).sum()),
                useful=sum(lens) - B)  # each row's first token comes from the prompt pass


def efficiency(c):
    """tokens per pass (per running row), draft hit rate, and the split of the computed token positions."""
    rp, slots = max(c["row_passes"], 1), max(c["slots"], 1)
    return dict(tok_per_pass=(c["accepted"] + c["row_passes"]) / rp,
                hit_rate=c["accepted"] / c["drafted"] if c["drafted"] else "",
                work_eff=c["useful"] / slots, draft_waste=(c["drafted"] - c["accepted"]) / slots,
                idle_waste=c["idle_slots"] / slots)


def gpu_state(device):
    """(temperature C, SM clock MHz) if the driver reports them (needs pynvml), else ("", "")."""
    try:
        return int(torch.cuda.temperature(device)), int(torch.cuda.clock_rate(device))
    except Exception:
        return "", ""


def run_cell(dec, cost, config, g, prompts, lens, jobs, methods, clock, device, min_runs=4):
    """All methods on every job of one (group, batch size). The order of the methods is counterbalanced from run
    to run, so no method always runs first or last (a GPU that warms up and lowers its clock during a cell would otherwise
    favour whichever method runs first). Cells with fewer than min_runs jobs repeat their jobs (timing repeats)
    so that every method still runs in several positions. Returns per-run records."""
    recs = []
    for kw in (0, 1, 4):  # warm-up: the plain path, the per-row path and the widest draft
        dec.generate([prompts[i] for i in jobs[0]], 6, k=kw)
    reps = max(1, math.ceil(min_runs / len(jobs)))
    runs = [(ji, rep, job) for rep in range(reps) for ji, job in enumerate(jobs)]
    for run, (ji, rep, job) in enumerate(runs):
        P, Ls = [prompts[i] for i in job], [lens[i] for i in job]
        # counterbalanced order (A..Z then Z..A): over each pair of runs every method has the same mean position,
        # so a linear drift during the cell cancels; the starting method also moves from pair to pair
        rot = ((run // 2) * max(1, len(methods) // max(1, len(runs) // 2))) % len(methods)
        order = methods[rot:] + methods[:rot]
        if run % 2:
            order = order[::-1]
        out = {}
        for m in order:
            ctrl = C.make(m, cost, config, g)
            out[m] = (dec.generate(P, Ls, controller=ctrl, clock=clock), ctrl)
        ref = out["fixed_0"][0].tokens
        for m in methods:
            r, ctrl = out[m]
            same, total = agreement(r.tokens, ref, Ls)
            ks = list(ctrl.history) or [0]
            decode = r.total_ms - r.ttft_ms
            recs.append(dict(method=m, job=ji, rep=rep, order=order.index(m), prompts=len(job),
                             tokens=sum(Ls), passes=r.steps, ttft_ms=r.ttft_ms, total_ms=r.total_ms, decode_ms=decode,
                             mean_k=sum(ks) / len(ks), plain_share=sum(k == 0 for k in ks) / len(ks),
                             agree=same / max(total, 1), overhead_us=ctrl.overhead_us(),
                             overhead_pct=100 * ctrl.overhead_s * 1000 / max(decode, 1e-9),
                             **work_counts(r, len(job), Ls)))
        del out
        bb.free_memory(device)
    return recs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", default=bb.DEFAULT_MODEL_DIR)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--heads", default="runs/night1/teacher_kl_ml/final.pt")
    ap.add_argument("--config", default="results/controller/controller_config.json")
    ap.add_argument("--cost", default="results/hpc/cost_table.csv")
    ap.add_argument("--out", default="results/controller")
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--batch_sizes", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--n_single", type=int, default=16)
    ap.add_argument("--n_batches", default="4:4,16:2,64:1")
    ap.add_argument("--max_new", type=int, default=128)
    ap.add_argument("--min_runs", type=int, default=4,
                    help="cells with fewer batches repeat them (timing repeats, method order rotated)")
    ap.add_argument("--mem_cap_gib", type=float, default=None)
    ap.add_argument("--mem_reserve_gib", type=float, default=0.5)
    args = ap.parse_args(argv)
    if "fixed_0" not in args.methods:
        args.methods = ["fixed_0"] + args.methods
    args.methods = ["fixed_0"] + [m for m in args.methods if m != "fixed_0"]
    os.makedirs(args.out, exist_ok=True)
    try:
        _main(args)
    except SystemExit:
        raise
    except BaseException as e:
        with open(os.path.join(args.out, "controller_bench.log"), "a") as fh:
            what = ("OUT OF GPU MEMORY" if isinstance(e, torch.cuda.OutOfMemoryError) else
                    "INTERRUPTED (Ctrl+C)" if isinstance(e, KeyboardInterrupt) else "ERROR")
            fh.write(f"\n{what} ({type(e).__name__}):\n" + traceback.format_exc())
        raise


def _main(args):
    log_path = os.path.join(args.out, "controller_bench.log")
    if os.path.exists(log_path):
        os.remove(log_path)
    log = bb.Logger(log_path)
    device = bb.pick_device()
    clock = bb.Clock(device)
    hw = bb.hardware_info(device)
    hw["memory"] = bb.cap_gpu_memory(device, args.mem_cap_gib, args.mem_reserve_gib)
    with open(args.config) as fh:
        config = json.load(fh)
    cost = C.CostModel.from_csv(args.cost, diverged=config.get("plain_after_divergence_ms") or None)
    log(f"===== {bb.now()}  bench_controller.py  heads={args.heads}\nhardware: {hw}")
    log(f"controller settings: {config['adaptive']} (tuned on {config.get('tuned_on')})")
    preds = {}
    pp = os.path.join(args.out, "sim_predictions.csv")
    if os.path.exists(pp):
        with open(pp) as fh:
            preds = {(r["method"], r["group"], int(r["batch"])): float(r["predicted_speedup"]) for r in csv.DictReader(fh)}
    n_batches = {int(a): int(b) for a, b in (x.split(":") for x in args.n_batches.split(","))}
    sets = torch.load(os.path.join(args.data_dir, "eval_sets.pt"), weights_only=False)["sets"]
    groups = list(sets)
    model, tok = bb.load_base(args.model_dir, torch.bfloat16, device)
    dec = SD.load_decoder(model, args.heads)
    log(f"\nmethods: {', '.join(args.methods)}; each prompt generates its clean answer (8..{args.max_new} tokens), "
        f"greedy, bfloat16; batch 1 = {args.n_single} prompts, batches per size {n_batches}")

    job_rows, rows = [], []
    for g in groups:
        prompts, lens = HB.group_prompts(sets[g], args.max_new)
        for B in args.batch_sizes:
            jobs = HB.batches_for(B, args.n_single, n_batches, len(prompts))
            gpu0 = gpu_state(device)
            try:
                recs = run_cell(dec, cost, config, g, prompts, lens, jobs, args.methods, clock, device, args.min_runs)
            except torch.cuda.OutOfMemoryError:
                bb.free_memory(device)
                FA.use(model, "sdpa_fold")
                rows.append(dict(group=g, batch=B, method="all", status="OOM"))
                log(f"  {g:<9} batch {B:>2}: does not fit in GPU memory (recorded as OOM)")
                break  # larger batches will not fit either
            for r in recs:
                job_rows.append(dict(group=g, batch=B, **{k: (round(v, 4) if isinstance(v, float) else v)
                                                          for k, v in r.items()}))
            gpu1 = gpu_state(device)
            per = {m: [r for r in recs if r["method"] == m] for m in args.methods}
            n_runs = len(per["fixed_0"])
            t0 = [r["total_ms"] for r in per["fixed_0"]]
            d0 = [r["decode_ms"] for r in per["fixed_0"]]
            fixed = [m for m in args.methods if m.startswith("fixed_")]
            oracle_m = min(fixed, key=lambda m: sum(r["total_ms"] for r in per[m]))
            t_or = sum(r["total_ms"] for r in per[oracle_m])
            cells = []
            for m in args.methods:
                tm = [r["total_ms"] for r in per[m]]
                dm = [r["decode_ms"] for r in per[m]]
                sp = sum(t0) / sum(tm)
                lo, hi = bootstrap_ratio(t0, tm)
                row = dict(group=g, batch=B, method=m, status="ok", jobs=len(jobs), runs=n_runs,
                           tokens=sum(r["tokens"] for r in per[m]),
                           total_ms=round(sum(tm), 1), decode_ms=round(sum(dm), 1),
                           tok_s=round(sum(r["tokens"] for r in per[m]) / sum(tm) * 1000, 2),
                           speedup=round(sp, 4), decode_speedup=round(sum(d0) / sum(dm), 4),
                           ci_lo=round(lo, 4) if lo else "", ci_hi=round(hi, 4) if hi else "",
                           pct_oracle=round(t_or / sum(tm), 4), oracle=oracle_m,
                           mean_k=round(sum(r["mean_k"] for r in per[m]) / len(per[m]), 3),
                           plain_share=round(sum(r["plain_share"] for r in per[m]) / len(per[m]), 3),
                           agree=round(sum(r["agree"] for r in per[m]) / len(per[m]), 5),
                           overhead_us=round(sum(r["overhead_us"] for r in per[m]) / len(per[m]), 2),
                           overhead_pct=round(sum(r["overhead_pct"] for r in per[m]) / len(per[m]), 4),
                           predicted=preds.get((m, g, B), ""), gpu_temp_c=f"{gpu0[0]}-{gpu1[0]}" if gpu0[0] != "" else "",
                           sm_clock_mhz=f"{gpu0[1]}-{gpu1[1]}" if gpu0[1] != "" else "",
                           **{k: (round(v, 4) if v != "" else "") for k, v in efficiency(
                               {c: sum(r[c] for r in per[m]) for c in WORK}).items()})
                rows.append(row)
                cells.append(f"{m.replace('fixed_', 'k')} {sp:.2f}")
            ad = [r for r in rows if r["group"] == g and r["batch"] == B and r["method"] == "adaptive"]
            extra = ""
            if ad:
                a = ad[0]
                ci = f" [{a['ci_lo']:.2f}-{a['ci_hi']:.2f}]" if a["ci_lo"] != "" else ""
                pr = (f"; generation only {a['decode_speedup']:.2f}x, simulator predicted {a['predicted']:.2f}x"
                      if a["predicted"] != "" else "")
                extra = f" | adaptive {a['speedup']:.2f}x{ci} = {a['pct_oracle']:.0%} of oracle ({oracle_m}){pr}"
            gpu = (f" | GPU {gpu0[0]}->{gpu1[0]} C, {gpu0[1]}->{gpu1[1]} MHz" if gpu0[0] != "" else "")
            log(f"  {g:<9} batch {B:>2} ({n_runs} runs): " + "  ".join(cells) + extra + gpu)

    HB.write_csv(os.path.join(args.out, "controller_jobs.csv"), job_rows)
    HB.write_csv(os.path.join(args.out, "controller_bench.csv"), rows)

    # ---- overall comparison
    ok = [r for r in rows if r.get("status") == "ok"]
    cells = sorted({(r["group"], r["batch"]) for r in ok})
    log(f"\nover all {len(cells)} group x batch cells that fit (geometric mean; worst cell; % of the oracle):")
    log("    " + f"{'method':<14}{'speedup':>9}{'worst':>8}{'of oracle':>11}{'mean k':>8}{'plain passes':>13}"
        f"{'same tokens':>12}{'us/decision':>12}{'of decode':>10}{'gen. only':>11}{'simulated':>10}")
    summary = []
    for m in args.methods:
        rr = [r for r in ok if r["method"] == m]
        if not rr:
            continue
        gm = HB_geomean([r["speedup"] for r in rr])
        po = HB_geomean([r["pct_oracle"] for r in rr])
        worst = min(r["speedup"] for r in rr)
        s = dict(method=m, geomean_speedup=round(gm, 4), worst=round(worst, 4), pct_oracle=round(po, 4),
                 decode_geomean=round(HB_geomean([r["decode_speedup"] for r in rr]), 4),
                 mean_k=round(sum(r["mean_k"] for r in rr) / len(rr), 3),
                 plain_share=round(sum(r["plain_share"] for r in rr) / len(rr), 3),
                 agree=round(min(r["agree"] for r in rr), 5),
                 overhead_us=round(sum(r["overhead_us"] for r in rr) / len(rr), 2),
                 overhead_pct=round(max(r["overhead_pct"] for r in rr), 4))
        pr = [r["predicted"] for r in rr if r["predicted"] != ""]
        s["predicted"] = round(HB_geomean(pr), 4) if len(pr) == len(rr) else ""
        summary.append(s)
        sim = f"{s['predicted']:>9.3f}x" if s["predicted"] != "" else f"{'-':>10}"
        log("    " + f"{m:<14}{gm:>8.3f}x{worst:>7.3f}x{po:>10.1%}{s['mean_k']:>8.2f}{s['plain_share']:>12.0%}"
            f"{s['agree']:>12.2%}{s['overhead_us']:>12.1f}{s['overhead_pct']:>9.2f}%{s['decode_geomean']:>10.3f}x{sim}")
    log("  'same tokens' = the lowest share of output tokens identical to plain decoding in any cell (greedy, "
        "bfloat16: kernels differ between k, so near-ties can flip; float32 is exact, step 2); 'of decode' = the "
        "controller's CPU time as a share of generation time (worst cell); 'gen. only' = speedup of the "
        "generation phase (prompt pass excluded); 'simulated' = the replay simulator's prediction of that, for the "
        "same prompts (sim_controller.py)")

    # ---- the heads vs the GPU: which method uses the heads best, which uses the GPU's work best, which is fastest
    log("\nper batch size, mean over the prompt groups (speedup: geometric mean): heads = tokens per pass and draft "
        "hit rate; GPU = work efficiency (share of computed token positions that become output) and where the rest "
        "went (rejected drafts / finished rows)")
    log("    " + f"{'batch':>5}  {'method':<14}{'tok/pass':>9}{'hit rate':>9}{'work eff':>9}{'rejected':>9}"
        f"{'idle':>7}{'speedup':>9}")
    ranking = []
    for B in sorted({b for _, b in cells}):
        per = {}
        for m in args.methods:
            rr = [r for r in ok if r["method"] == m and r["batch"] == B]
            if not rr:
                continue
            mean = lambda c: sum(r[c] for r in rr) / len(rr)
            hits = [r["hit_rate"] for r in rr if r["hit_rate"] != ""]
            per[m] = dict(batch=B, method=m, tok_per_pass=round(mean("tok_per_pass"), 4),
                          hit_rate=round(sum(hits) / len(hits), 4) if hits else "",
                          work_eff=round(mean("work_eff"), 4), draft_waste=round(mean("draft_waste"), 4),
                          idle_waste=round(mean("idle_waste"), 4),
                          speedup=round(HB_geomean([r["speedup"] for r in rr]), 4))
            d = per[m]
            hr = f"{d['hit_rate']:>9.1%}" if d["hit_rate"] != "" else f"{'-':>9}"
            log("    " + f"{B:>5}  {m:<14}{d['tok_per_pass']:>9.2f}{hr}{d['work_eff']:>9.1%}{d['draft_waste']:>9.1%}"
                f"{d['idle_waste']:>7.1%}{d['speedup']:>8.3f}x")
        spec = {m: d for m, d in per.items() if m != "fixed_0"} or per
        best = {"heads (tokens per pass)": max(spec, key=lambda m: spec[m]["tok_per_pass"]),
                "GPU work efficiency": max(spec, key=lambda m: spec[m]["work_eff"]),
                "speed (end to end)": max(per, key=lambda m: per[m]["speedup"])}
        log("    " + f"{'':>5}  best: " + "; ".join(f"{what}: {m}" for what, m in best.items()))
        for d in per.values():
            ranking.append(dict(d, **{f"best_{w.split(' ')[0].lower()}": int(best[w] == d["method"]) for w in best}))
    HB.write_csv(os.path.join(args.out, "controller_efficiency.csv"), ranking)
    log("  plain decoding is left out of both 'best' choices: it drafts nothing, and no drafting method can beat its work "
        "efficiency (drafting only adds positions that may be rejected) - speculation trades wasted work for fewer "
        "passes, which pays only while the GPU has spare compute (step 3 roofline). Work efficiency counts every position a pass "
        "computes, B x (k+1): output tokens / all; rejected = drafts the base model refused; idle = rows of the batch "
        "that had already finished (a static batch keeps computing them; continuous batching, step 5, refills them)")
    bb.save_json(os.path.join(args.out, "controller_meta.json"),
                 {"created": bb.now(), "hardware": hw, "base_model": bb.model_meta(args.model_dir), "args": vars(args),
                  "config": config, "summary": summary, "efficiency": ranking})
    log(f"\nwrote {args.out}/: controller_bench.csv, controller_jobs.csv, controller_efficiency.csv, "
        "controller_meta.json (then: python plot_hpc.py)")


def HB_geomean(xs):
    import math
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


if __name__ == "__main__":
    main()
