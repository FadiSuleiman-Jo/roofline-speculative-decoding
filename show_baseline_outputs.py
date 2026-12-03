#!/usr/bin/env python3
"""Show what the baseline benchmark actually generated: each prompt and the base model's output.

Uses the same prompts, batching and decoding loop as bench_baseline.py (greedy, never stops early,
128 new tokens), so the text shown is exactly what the benchmark timed.

    python show_baseline_outputs.py                      # 3 prompts per group, batch 1
    python show_baseline_outputs.py --group mmlu_pro --n 5   # one group, more examples
    python show_baseline_outputs.py --group mmlu_pro supergpqa
    python show_baseline_outputs.py --batch 16           # decode as part of a batch of 16, as in the benchmark
    python show_baseline_outputs.py --prompt "The capital of France is"   # any text of your own

Writes results/baseline_samples.txt (readable) and results/baseline_samples.jsonl (with token ids).
"""
import argparse
import json
import os

import torch

from bench_baseline import DEFAULT_MODEL_DIR, generate_ar, left_pad, load_base, pick_device
from make_eval_sets import clean_answer


def repeated_4gram_fraction(ids):
    seen, rep = set(), 0
    grams = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    for g in grams:
        rep += g in seen
        seen.add(g)
    return rep / len(grams) if grams else 0.0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--group", nargs="+", default=["all"],
                    help="prompt groups to show, e.g. --group mmlu_pro supergpqa (default: all groups)")
    ap.add_argument("--n", type=int, default=3, help="prompts to show per group")
    ap.add_argument("--start", type=int, default=0, help="index of the first prompt to show")
    ap.add_argument("--batch", type=int, default=1, help="decode inside a batch of this size, like the benchmark")
    ap.add_argument("--new_tokens", type=int, default=128)
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16",
                    help="bfloat16 = what the benchmark timed; float32 = the exact reference")
    ap.add_argument("--prompt", default=None, help="decode this text instead of the benchmark prompts")
    args = ap.parse_args(argv)

    device = pick_device()
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    model, tok = load_base(args.model_dir, dtype, device)
    eos = tok.eos_token_id

    # (group, index, prompt token ids) for every prompt to show
    if args.prompt is not None:
        jobs = [("custom", 0, tok(args.prompt, add_special_tokens=False).input_ids)]
        groups = {"custom": [jobs[0][2]]}
    else:
        sets = torch.load(os.path.join(args.data_dir, "eval_sets.pt"), weights_only=False)["sets"]
        names = list(sets) if "all" in args.group else args.group
        unknown = [g for g in names if g not in sets]
        if unknown:
            raise SystemExit(f"unknown group(s) {unknown}; eval_sets.pt has {list(sets)}")
        groups = {g: [s[:st + 1].tolist() for s, st in zip(sets[g]["seqs"], sets[g]["starts"])] for g in names}
        jobs = [(g, i, groups[g][i]) for g in names
                for i in range(args.start, min(args.start + args.n, len(groups[g])))]

    os.makedirs(args.out, exist_ok=True)
    txt_path = os.path.join(args.out, "baseline_samples.txt")
    jsonl_path = os.path.join(args.out, "baseline_samples.jsonl")
    lines, records = [], []
    for g, i, prompt in jobs:
        # the benchmark's batch of size B holds prompts 0..B-1 of the group (cycling if B > group size);
        # put this prompt in row 0 and fill the rest the same way
        pool = groups[g]
        rows = [prompt] + [pool[(i + j) % len(pool)] for j in range(1, args.batch)]
        ids, mask = left_pad(rows, tok.pad_token_id, device)
        out, _, _ = generate_ar(model, ids, mask, args.new_tokens)
        gen = out[0].tolist()
        stop = gen.index(eos) if eos in gen else None
        upto_eos = gen[:stop + 1] if stop is not None else gen
        # the same rules make_eval_sets.py uses to cut answers before they are scored
        cut, why = clean_answer(g, prompt, upto_eos, tok, max_tokens=args.new_tokens)
        rep = repeated_4gram_fraction(gen[:cut])

        head = (f"{'=' * 20} {g} #{i}  | prompt {len(prompt)} tokens | {len(gen)} generated, clean answer {cut} "
                f"(cut: {why}) | batch {args.batch} | {args.dtype} greedy | repeated 4-grams {rep:.0%}")
        block = [head, "--- PROMPT", tok.decode(prompt), "--- CLEAN ANSWER (what evaluation scores)", tok.decode(gen[:cut])]
        if cut < len(gen):
            block += [f"--- REMOVED after the cut ({why}); the timing benchmark still generates these tokens",
                      tok.decode(gen[cut:])]
        block.append("")
        print("\n".join(block), flush=True)
        lines += block
        records.append({"group": g, "index": i, "batch": args.batch, "dtype": args.dtype,
                        "prompt": tok.decode(prompt), "output": tok.decode(gen), "eos_at": stop, "clean_len": cut, "cut": why,
                        "repeated_4gram_fraction": rep, "prompt_ids": prompt, "output_ids": gen})

    with open(txt_path, "w") as f:
        f.write("\n".join(lines))
    with open(jsonl_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"saved {txt_path} and {jsonl_path}")


if __name__ == "__main__":
    main()
