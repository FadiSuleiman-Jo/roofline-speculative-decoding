#!/usr/bin/env python3
"""Step 4: choose the heads' output vocabulary (the tokens this workload actually produces).

Only the HEADS predict over this subset. The base model keeps all of its tokens, so verification
and the output distribution are unchanged; a token outside the subset just can't be drafted.

  1. rank tokens by how often the base model PREDICTS them (greedy) on training text,
     plus how often they appear in the text itself
  2. on held-out text, measure coverage for several sizes N:
       greedy  = share of the base model's greedy tokens inside the top N (greedy-mode ceiling)
       mass    = average probability mass inside the top N            (sampling-mode ceiling)
       text    = share of the actual next tokens inside the top N
  3. pick the smallest N whose greedy coverage reaches --target, add special tokens, digits,
     operators and whitespace, round up to a multiple of 128 and save vocab/head_vocab.pt
"""
import argparse
import csv
import math
import os

import numpy as np
import torch

import common

CANDIDATES = [4096, 8192, 12288, 16384, 24576, 32768, 49152, 65536]
FORCE_STRINGS = (list("0123456789") + list("+-*/=()%.,:;$<>#?!'\"")
                 + [" +", " -", " *", " /", " =", " $", " (", " )", "####", "<<", ">>",
                    "\n", "\n\n", " ", "  ", "   ", "\t", " \n"])


def forced_ids(tok, V):
    ids = set(i for i in tok.all_special_ids if 0 <= i < V)
    ids.add(tok.eos_token_id)
    for s in FORCE_STRINGS:
        ids.update(tok(s, add_special_tokens=False).input_ids)
    return sorted(i for i in ids if 0 <= i < V)


@torch.no_grad()
def greedy_counts(model, blocks, bs, device, chunk):
    V = common.vocab_size(model)
    counts = torch.zeros(V, dtype=torch.long, device=device)
    n_batches = math.ceil(blocks.shape[0] / bs)
    for i, s in enumerate(range(0, blocks.shape[0], bs)):
        ids = blocks[s:s + bs].to(device)
        f = common.base_features(model, ids, chunk=chunk)
        counts += torch.bincount(f["greedy"].reshape(-1), minlength=V)
        if (i + 1) % max(1, n_batches // 10) == 0 or i + 1 == n_batches:
            print(f"  predicted {min(s + bs, blocks.shape[0]) * blocks.shape[1]:,} positions", flush=True)
    return counts.cpu()


@torch.no_grad()
def coverage(model, seqs, rank, sizes, device, chunk, masks=None):
    """seqs: list of (ids (1,L) tensor, first position to score). Returns per-size dicts."""
    V = rank.numel()
    rank = rank.to(device)
    order = torch.argsort(rank)  # token ids sorted by rank
    sizes = [min(n, V) for n in sizes]
    g_hit = torch.zeros(len(sizes), device=device)
    t_hit = torch.zeros(len(sizes), device=device)
    mass = torch.zeros(len(sizes), dtype=torch.float64, device=device)
    m_hit = torch.zeros(len(masks or []), device=device)
    m_mass = torch.zeros(len(masks or []), dtype=torch.float64, device=device)
    m_text = torch.zeros(len(masks or []), device=device)
    n = 0
    lm_head = model.get_output_embeddings()
    for ids, start in seqs:
        ids = ids.to(device)
        f = common.base_features(model, ids, chunk=chunk)
        h = f["h"][0, start:ids.shape[1] - 1]
        nxt = ids[0, start + 1:]
        greedy = f["greedy"][0, start:ids.shape[1] - 1]
        for s in range(0, h.shape[0], chunk):
            lg = lm_head(h[s:s + chunk]).float()
            p = lg.softmax(-1)
            cum = p[:, order].cumsum(-1)
            gr, tr = rank[greedy[s:s + chunk]], rank[nxt[s:s + chunk]]
            for j, N in enumerate(sizes):
                g_hit[j] += (gr < N).sum()
                t_hit[j] += (tr < N).sum()
                mass[j] += cum[:, N - 1].double().sum()
            for j, m in enumerate(masks or []):
                m_hit[j] += m[greedy[s:s + chunk]].sum()
                m_text[j] += m[nxt[s:s + chunk]].sum()
                m_mass[j] += (p * m).sum(-1).double().sum()
            n += lg.shape[0]
            del lg, p, cum
    rows = [{"N": N, "greedy": float(g_hit[j] / n), "mass": float(mass[j] / n), "text": float(t_hit[j] / n)}
            for j, N in enumerate(sizes)]
    exact = [{"greedy": float(m_hit[j] / n), "mass": float(m_mass[j] / n), "text": float(m_text[j] / n)}
             for j in range(len(masks or []))]
    return rows, exact, n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", default=common.DEFAULT_MODEL_DIR)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out", default="vocab")
    ap.add_argument("--pred_tokens", default="1M", help="training positions on which to count the base model's predictions")
    ap.add_argument("--val_tokens", default="200k", help="held-out positions for the coverage table")
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--data_weight", type=float, default=0.5, help="weight of raw text frequency vs predicted frequency")
    ap.add_argument("--target", type=float, default=0.99, help="greedy coverage the chosen N must reach on held-out text")
    ap.add_argument("--n", type=int, default=0, help="force this vocabulary size instead of choosing by --target")
    ap.add_argument("--candidates", type=int, nargs="+", default=CANDIDATES)
    args = ap.parse_args(argv)

    device = common.pick_device()
    model, tok = common.load_base(args.model_dir, dtype=torch.bfloat16, device=device)
    V = common.vocab_size(model)
    os.makedirs(args.out, exist_ok=True)

    print("counting token frequencies in train.bin ...")
    train = common.read_tokens(os.path.join(args.data_dir, "train.bin"))
    data_counts = torch.from_numpy(np.bincount(train, minlength=V)[:V].astype(np.int64))

    n_blocks = max(1, common.parse_count(args.pred_tokens) // args.seq_len)
    print(f"counting the base model's greedy predictions on {n_blocks * args.seq_len:,} training positions ...")
    blocks = common.TokenBlocks(os.path.join(args.data_dir, "train.bin"), args.seq_len, seed=12345).batch(0, n_blocks)
    pred_counts = greedy_counts(model, blocks, args.bs, device, args.chunk)

    score = pred_counts.double() / pred_counts.sum() + args.data_weight * data_counts.double() / data_counts.sum()
    order = torch.argsort(-score, stable=True)
    rank = torch.empty(V, dtype=torch.long)
    rank[order] = torch.arange(V)
    used = int((score > 0).sum())
    print(f"{used:,} of {V:,} token ids ever appear or get predicted")

    val_blocks = common.TokenBlocks(os.path.join(args.data_dir, "val.bin"), args.seq_len).sequential(
        max(1, common.parse_count(args.val_tokens) // args.seq_len))
    seqs = [(val_blocks[i:i + 1], 0) for i in range(val_blocks.shape[0])]
    sizes = sorted(set(min(n, V) for n in args.candidates + [V]))
    print("measuring coverage on held-out text ...")
    rows, _, npos = coverage(model, seqs, rank, sizes, device, args.chunk)

    print(f"\ncoverage on {npos:,} held-out positions")
    print(f"{'N':>8} {'greedy':>8} {'mass':>8} {'text':>8}")
    for r in rows:
        print(f"{r['N']:>8} {r['greedy']:>8.4f} {r['mass']:>8.4f} {r['text']:>8.4f}")

    if args.n:
        N = min(args.n, V)
        reason = "forced with --n"
    else:
        ok = [r["N"] for r in rows if r["greedy"] >= args.target]
        N = ok[0] if ok else V
        reason = f"smallest candidate with greedy coverage >= {args.target}"
    chosen = set(order[:N].tolist()) | set(forced_ids(tok, V))
    extra = 0
    while len(chosen) % 128 and len(chosen) < V:
        chosen.add(int(order[N + extra]))
        extra += 1
    ids = torch.tensor(sorted(chosen), dtype=torch.long)
    mask = torch.zeros(V, dtype=torch.float32)
    mask[ids] = 1.0

    # exact coverage of the final set (held-out text, and the generated eval groups if present)
    _, exact, _ = coverage(model, seqs, rank, [], device, args.chunk, masks=[mask.to(device)])
    final = {"heldout": exact[0]}
    eval_path = os.path.join(args.data_dir, "eval_sets.pt")
    if os.path.exists(eval_path):
        ev = torch.load(eval_path, weights_only=False)["sets"]
        for name, s in ev.items():
            gseqs = [(x[None], st) for x, st in zip(s["seqs"], s["starts"]) if x.numel() - 1 > st]
            _, ex, _ = coverage(model, gseqs, rank, [], device, args.chunk, masks=[mask.to(device)])
            final[f"gen_{name}"] = ex[0]

    torch.save({"ids": ids, "size": ids.numel(), "full_vocab": V}, os.path.join(args.out, "head_vocab.pt"))
    with open(os.path.join(args.out, "coverage.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["N", "greedy", "mass", "text"])
        w.writeheader()
        w.writerows(rows)
    common.save_json(os.path.join(args.out, "head_vocab_meta.json"), {
        "created": common.now(), "base_model": common.model_meta(args.model_dir), "size": ids.numel(),
        "top_n": N, "reason": reason, "forced_tokens": len(forced_ids(tok, V)), "full_vocab": V,
        "args": vars(args), "candidates": rows, "final_coverage": final})

    print(f"\nhead vocabulary: {ids.numel():,} tokens (top {N:,} + forced, rounded to 128) -- {reason}")
    for name, c in final.items():
        print(f"  {name:<14} greedy {c['greedy']:.4f}  mass {c['mass']:.4f}  text {c['text']:.4f}")
    print(f"saved {os.path.join(args.out, 'head_vocab.pt')} (head output layer is {ids.numel() / V:.1%} of the full one)")


if __name__ == "__main__":
    main()
