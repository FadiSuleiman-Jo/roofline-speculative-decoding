#!/usr/bin/env python3
"""Re-score saved heads on the current evaluation sets, without training.

Use it after rebuilding data/eval_sets.pt (for example with clean answers): it loads every variant's
exported heads from a training run, scores them exactly as train_heads.py does during training,
and additionally

  * tries every mix of variants across head positions (head 1 from one variant, head 2 from
    another, ...) and reports whether the best mix beats the best single variant,
  * compares tokens per pass with the run's own last evaluation (e.g. before vs after cleaning),
  * saves the per-position accept / reject results ("acceptance traces") that the controller
    simulation can replay later.

    python eval_heads.py --run runs/night1                 # heads from <variant>/final.pt
    python eval_heads.py --run runs/night1 --tag best

Writes <run>/eval_clean/: eval.csv, summary.md, mixed.csv, comparison.csv, acceptance_traces.pt, eval.log
"""
import argparse
import csv
import itertools
import math
import os
import time
import types

import torch

import common
import heads as H
import summarize
from train_heads import build_eval_sets, write_eval


@torch.no_grad()
def score(base, vocab, variants, sets, extra_ids, K, chunk, amp, device):
    """Per set: number of draft positions, per-variant per-head accept booleans, per-variant alpha."""
    out = {}
    for set_name, batches in sets.items():
        match = {v.name: [[] for _ in range(K)] for v in variants}
        alpha = {v.name: torch.zeros(K, dtype=torch.float64, device=device) for v in variants}
        segments, n = [], 0
        for ids, lens, starts in batches:
            ids = ids.to(device)
            f = common.base_features(base, ids, extra_ids, vocab.ids, True, chunk)
            with amp:
                outs = {v.name: v.module(f["h"], f["extras"] if v.multi_layer else None) for v in variants}
            for b in range(ids.shape[0]):
                s, e = int(starts[b]), int(lens[b]) - 1 - K  # draft positions t = s..e
                if e < s:
                    continue
                n += e - s + 1
                segments.append(e - s + 1)
                for k in range(1, K + 1):
                    g = f["greedy"][b, s + k:e + 1 + k]
                    p = (f["teacher"][b, s + k:e + 1 + k].float() - f["lse"][b, s + k:e + 1 + k, None]).exp()
                    for v in variants:
                        logits = vocab.logits(outs[v.name][k - 1][b, s:e + 1]).float()
                        match[v.name][k - 1].append((vocab.to_full(logits.argmax(-1)) == g).cpu())
                        alpha[v.name][k - 1] += torch.minimum(p, logits.softmax(-1)).sum().double()
            del f, outs
        out[set_name] = {
            "n": n, "segments": segments,
            "match": {v: torch.stack([torch.cat(m) if m else torch.zeros(0, dtype=torch.bool) for m in ms])
                      for v, ms in match.items()},  # (K, n) booleans
            "alpha": {v: (a / max(n, 1)).tolist() for v, a in alpha.items()},
        }
    return out


def metrics(match, alpha, n):
    """Same definitions as train_heads.evaluate: agree_k, chain_k, tokens per pass, alpha."""
    K = match.shape[0]
    agree = match.float().mean(1).tolist() if n else [0.0] * K
    chain = match.int().cumprod(0).float().mean(1).tolist() if n else [0.0] * K
    tps = [1.0 + sum(chain[:k]) for k in range(K + 1)]
    tps_alpha = [1.0 + sum(math.prod(alpha[:i + 1]) for i in range(k)) for k in range(K + 1)]
    return dict(n=n, agree=agree, chain=chain, alpha=alpha, tps=tps, tps_alpha=tps_alpha)


def best_mix(match_by_variant, K):
    """Exhaustive search over which variant supplies each head position. Returns, per draft length k,
    (best tokens per pass, combo) for mixes and for single variants."""
    names = list(match_by_variant)
    n = match_by_variant[names[0]].shape[1]
    single = {}
    for k in range(1, K + 1):
        single[k] = max(((1.0 + (float(match_by_variant[v][:k].int().cumprod(0).float().mean(1).sum()) if n else 0.0), v)
                         for v in names), key=lambda x: x[0])
    # a mix has to beat the best single variant strictly, so ties report that variant
    best = {k: (single[k][0], (single[k][1],) * k) for k in range(1, K + 1)}
    if n == 0:
        return best, single
    for combo in itertools.product(names, repeat=K):
        chain = torch.ones_like(match_by_variant[names[0]][0])
        tps = 1.0
        for k in range(1, K + 1):
            chain = chain & match_by_variant[combo[k - 1]][k - 1]
            tps += float(chain.float().mean()) if chain.numel() else 0.0
            if tps > best[k][0] + 1e-6:
                best[k] = (tps, combo[:k])
    return best, single


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/night1")
    ap.add_argument("--tag", default="final", help="which exported heads: final, best or last")
    ap.add_argument("--variants", nargs="+", default=None, help="default: every variant folder with <tag>.pt")
    ap.add_argument("--model_dir", default=common.DEFAULT_MODEL_DIR)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out", default=None, help="default: <run>/eval_clean")
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--eval_heldout_blocks", type=int, default=32)
    ap.add_argument("--eval_gen_prompts", type=int, default=100000, help="prompts per group (default: all)")
    ap.add_argument("--eval_bs", type=int, default=8)
    ap.add_argument("--logit_chunk", type=int, default=1024)
    args = ap.parse_args(argv)
    out_dir = args.out or os.path.join(args.run, "eval_clean")
    os.makedirs(out_dir, exist_ok=True)
    for name in ("eval.csv", "eval.log"):
        if os.path.exists(os.path.join(out_dir, name)):
            os.remove(os.path.join(out_dir, name))
    log = common.Logger(os.path.join(out_dir, "eval.log"))
    device = common.pick_device()
    amp = torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    t0 = time.time()

    base, tok = common.load_base(args.model_dir, dtype=torch.bfloat16, device=device)
    base_meta = common.model_meta(args.model_dir)
    names = args.variants or [v for v in H.VARIANTS if os.path.exists(os.path.join(args.run, v, f"{args.tag}.pt"))]
    if not names:
        raise SystemExit(f"no <variant>/{args.tag}.pt found in {args.run}")
    variants, vocab, ids0, step, tokens = [], None, None, 0, 0
    for name in names:
        # float32 heads under bfloat16 autocast: the same numerics as the evaluation during training
        module, voc, payload = H.load_heads(os.path.join(args.run, name, f"{args.tag}.pt"), base, dtype=torch.float32)
        ids = payload["head_vocab_ids"]
        if ids0 is None:
            vocab, ids0 = voc, ids
        elif (ids is None) != (ids0 is None) or (ids is not None and not torch.equal(ids, ids0)):
            raise SystemExit(f"{name} uses a different head vocabulary; evaluate it separately")
        if payload["base_model"].get("revision") != base_meta.get("revision"):
            log(f"WARNING: {name} was trained on {payload['base_model']}, evaluating on {base_meta}")
        variants.append(types.SimpleNamespace(name=name, module=module, multi_layer=module.fusion is not None,
                                              extra_layers=payload["extra_layers"]))
        step, tokens = payload.get("step", 0), payload.get("tokens_seen", 0)
    K = min(v.module.num_heads for v in variants)
    extra_ids = sorted({i for v in variants for i in v.extra_layers})
    log(f"===== {common.now()}  eval_heads.py  run={args.run} tag={args.tag} (step {step})")
    log(f"variants: {', '.join(names)} | {K} heads | head vocabulary {vocab.size:,} tokens")

    ns = types.SimpleNamespace(data_dir=args.data_dir, seq_len=args.seq_len, eval_heldout_blocks=args.eval_heldout_blocks,
                               eval_bs=args.eval_bs, eval_gen_prompts=args.eval_gen_prompts)
    sets = build_eval_sets(ns, tok.pad_token_id)
    log("eval sets: " + ", ".join(f"{k} ({sum(b[0].shape[0] for b in v)} seqs)" for k, v in sets.items()))

    scored = score(base, vocab, variants, sets, extra_ids, K, args.logit_chunk, amp, device)
    results = {v.name: {s: metrics(scored[s]["match"][v.name], scored[s]["alpha"][v.name], scored[s]["n"])
                        for s in sets} for v in variants}
    write_eval(types.SimpleNamespace(num_heads=K, out=out_dir), results, step, tokens, log)

    # mixing variants across head positions
    mix_rows = []
    log("\nbest single variant vs best mix of variants per head position (greedy tokens per pass):")
    for s in sets:
        best, single = best_mix(scored[s]["match"], K)
        for k in range(1, K + 1):
            gain = best[k][0] - single[k][0]
            mix_rows.append(dict(set=s, k=k, best_single=single[k][1], tps_single=round(single[k][0], 4),
                                 best_mix="+".join(best[k][1]), tps_mix=round(best[k][0], 4), gain=round(gain, 4)))
        log(f"  {s:<14} k={K}: single {single[K][1]} {single[K][0]:.3f} | mix {'+'.join(best[K][1])} "
            f"{best[K][0]:.3f} | gain {best[K][0] - single[K][0]:+.3f}")
    with open(os.path.join(out_dir, "mixed.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(mix_rows[0]))
        w.writeheader()
        w.writerows(mix_rows)

    # before (the run's own last evaluation) vs now
    old_path = os.path.join(args.run, "eval.csv")
    if os.path.exists(old_path):
        with open(old_path) as fh:
            old = [r for r in csv.DictReader(fh) if int(r["step"]) == step]
        before = {(r["variant"], r["set"]): float(r[f"tps_{K}"]) for r in old}
        cmp_rows = []
        log(f"\ntokens per pass with {K} heads: the run's last evaluation -> now")
        log(f"  {'variant':<16}" + "".join(f"{s:>22}" for s in sets))
        for v in variants:
            cells = []
            for s in sets:
                now_v = results[v.name][s]["tps"][K]
                was = before.get((v.name, s))
                cmp_rows.append(dict(variant=v.name, set=s, before=was, now=round(now_v, 4)))
                cells.append(f"{was:.2f} -> {now_v:.2f}" if was is not None else f"new: {now_v:.2f}")
            log(f"  {v.name:<16}" + "".join(f"{c:>22}" for c in cells))
        with open(os.path.join(out_dir, "comparison.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["variant", "set", "before", "now"])
            w.writeheader()
            w.writerows(cmp_rows)

    torch.save({"K": K, "variants": names, "tag": args.tag, "step": step,
                "sets": {s: {"segments": scored[s]["segments"], "match": scored[s]["match"]} for s in sets},
                "note": "match[variant] is a (K, n) bool tensor: head k's greedy guess at each draft position "
                        "equals the base model's token; segments = draft positions per sequence, in order"},
               os.path.join(out_dir, "acceptance_traces.pt"))
    log(f"\nevaluation took {time.time() - t0:.0f}s")
    summarize.main([out_dir])


if __name__ == "__main__":
    main()
