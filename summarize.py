#!/usr/bin/env python3
"""Step 6: compare the trained variants.

    python summarize.py runs/night1            # latest evaluation
    python summarize.py runs/night1 --step 0   # the zero-init starting point, for comparison

Prints, per prompt group, each variant's per-head agreement, sampling acceptance (alpha) and
greedy tokens per verification pass for draft lengths 1..K, and writes <run>/summary.md.
"""
import argparse
import csv
import os

import common


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--step", type=int, default=None, help="evaluation step to show (default: the latest)")
    args = ap.parse_args(argv)

    with open(os.path.join(args.run, "eval.csv")) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("eval.csv is empty")
    steps = sorted({int(r["step"]) for r in rows})
    step = steps[-1] if args.step is None else args.step
    rows = [r for r in rows if int(r["step"]) == step]
    # keep the last evaluation at that step (a resumed run can evaluate the same step twice)
    latest = {}
    for r in rows:
        latest[(r["variant"], r["set"])] = r
    K = sum(1 for c in rows[0] if c.startswith("agree_"))
    sets = list(dict.fromkeys(s for _, s in latest))
    variants = list(dict.fromkeys(v for v, _ in latest))

    out = [f"# Head variants in {args.run} at step {step} ({common.fmt_count(int(rows[0]['tokens']))} training tokens)", ""]
    out.append("agree_k: head k's guess equals the base model's greedy token. alpha_k: chance the draft is "
               "accepted in sampling mode. tokens/pass @k: greedy tokens per verification pass with a k-token draft.")
    for s in sets:
        n = latest[(variants[0], s)]["n"]
        out += ["", f"## {s} ({int(n):,} positions)", ""]
        hdr = (["variant"] + [f"agree_{k}" for k in range(1, K + 1)] + [f"alpha_{k}" for k in range(1, K + 1)]
               + [f"tokens/pass @{k}" for k in range(1, K + 1)])
        out.append("| " + " | ".join(hdr) + " |")
        out.append("|" + "---|" * len(hdr))
        for v in variants:
            r = latest[(v, s)]
            cells = ([v] + [f"{float(r[f'agree_{k}']):.3f}" for k in range(1, K + 1)]
                     + [f"{float(r[f'alpha_{k}']):.3f}" for k in range(1, K + 1)]
                     + [f"{float(r[f'tps_{k}']):.2f}" for k in range(1, K + 1)])
            out.append("| " + " | ".join(cells) + " |")
    cost = common.load_json(os.path.join(args.run, "training_cost.json"))
    if cost:
        out += ["", f"Training cost: {cost['train_hours']:.2f} h for {len(cost['variants'])} variants together, "
                f"{cost['tokens_per_s']:,.0f} tokens/s, peak memory {cost['peak_mem_gib']:.2f} GiB, "
                f"stopped: {cost['stopped']}, base model unchanged: {cost['base_unchanged']}."]
    text = "\n".join(out)
    print(text)
    with open(os.path.join(args.run, "summary.md"), "w") as f:
        f.write(text + "\n")
    print(f"\n(written to {os.path.join(args.run, 'summary.md')}; evaluated steps: {steps})")


if __name__ == "__main__":
    main()
