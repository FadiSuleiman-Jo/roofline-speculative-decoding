#!/usr/bin/env python3
"""Step 3: build the evaluation prompt groups, let the base model answer them greedily, and cut
every answer where it actually ends.

Groups (none of these texts are used for training):
  wikitext  WikiText-103 test + validation: article title (+ section heading) + the opening of a
            paragraph (>= 40 words), --prompt_tokens tokens in total; the model continues the article
  gsm8k     GSM8K test: grade-school math word problems, --shots worked examples (train split) in front
  mmlu_pro  MMLU-Pro test: 10-option questions from 14 subjects, balanced across subjects, with --shots
            chain-of-thought examples from its validation split
  supergpqa SuperGPQA: graduate-level 10-option questions from 285 disciplines, balanced across its
            13 top-level disciplines, with the same chain-of-thought examples

Clean answers. A base model does not stop after answering: it writes the next question, or loops.
That text is very easy to guess and would inflate acceptance, so each greedy answer is cut at the
first of these points (the text before the cut is exactly what the model would have written had it
stopped there, because greedy decoding is deterministic):
  answer_end    gsm8k: after "#### <number>";  mmlu_pro / supergpqa: after "The answer is (X)."
  next_item     before the next "Question:" (question groups) or the next section heading (wikitext)
  loop          where a --ngram-token stretch repeats one already written in the same answer
  copy          (wikitext only) where the answer starts copying a --ngram-token stretch of its prompt
  eos / max_tokens   the model ended the text itself / the --new_tokens limit was reached
The cut reasons are counted per group: report them next to acceptance results.

    python make_eval_sets.py            # generate and cut (~20 min for 4 x 256 prompts)
    python make_eval_sets.py --recut    # re-apply the cut rules to an existing eval_sets.pt (seconds)

Writes data/eval_sets.pt and data/eval_samples.txt.
"""
import argparse
import os
import re
from collections import Counter, defaultdict

import torch

import common

WIKITEXT = "Salesforce/wikitext"
GSM8K = "openai/gsm8k"
MMLU_PRO = "TIGER-Lab/MMLU-Pro"
SUPERGPQA = "m-a-p/SuperGPQA"
SUPERGPQA_MIRROR = "xDAN-Vision/SuperGPQA"
ALL_GROUPS = ["wikitext", "gsm8k", "mmlu_pro", "supergpqa"]
LETTERS = "ABCDEFGHIJ"
REASONS = ["answer_end", "next_item", "loop", "copy", "eos", "max_tokens"]


# --------------------------------------------------------------- prompt sources
HEADING = re.compile(r"^((?:= )+)(.*?)((?: =)+)$")


def wikitext_articles(args):
    """Articles of WikiText-103 test + validation as (title, [(section or None, paragraph), ...])."""
    articles = []
    for split in ("test", "validation"):
        rows = common.load_hf_dataset(WIKITEXT, "wikitext-103-raw-v1", split, streaming=True,
                                      revision=args.wikitext_revision)
        title, section, paras = None, None, []
        for r in rows:
            line = r["text"].strip()
            if not line:
                continue
            m = HEADING.match(line)
            if m:
                level = m.group(1).count("=")
                if level == 1:
                    if title is not None:
                        articles.append((title, paras))
                    title, section, paras = m.group(2).strip(), None, []
                else:
                    section = (level, m.group(2).strip())
            elif title is not None and len(line.split()) >= args.min_words:
                paras.append((section, line))
        if title is not None:
            articles.append((title, paras))
    return [a for a in articles if a[1]]


def wikitext_prompts(args):
    """Title (+ section heading) + paragraph, one paragraph per article in turn so prompts are spread
    over many articles. The token cut to --prompt_tokens happens in collect()."""
    articles = wikitext_articles(args)
    for i in range(max(len(p) for _, p in articles)):
        for title, paras in articles:
            if i < len(paras):
                section, text = paras[i]
                head = f"= {title} =\n"
                if section is not None:
                    level, name = section
                    head += f"{'= ' * level}{name}{' =' * level}\n"
                yield head + text


def gsm8k_prompts(args):
    train = common.load_hf_dataset(GSM8K, "main", "train", streaming=True, revision=args.gsm8k_revision)
    demos = []
    for r in train:
        demos.append(f"Question: {r['question']}\nAnswer: {r['answer']}\n\n")
        if len(demos) == args.shots:
            break
    for r in common.load_hf_dataset(GSM8K, "main", "test", streaming=True, revision=args.gsm8k_revision):
        yield "".join(demos) + f"Question: {r['question']}\nAnswer:"


def mmlu_question(r):
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(r["options"][:len(LETTERS)]))
    return f"Question: {r['question']}\nOptions:\n{opts}\nAnswer:"


def mmlu_cot(r):
    cot = (r.get("cot_content") or "").strip()
    if cot.startswith("A:"):
        cot = cot[2:].strip()
    return cot or f"The answer is ({r['answer']})."


def cot_demos(args):
    """--shots worked chain-of-thought examples from the MMLU-Pro validation split: the shortest ones,
    each from a different subject, so prompts stay compact."""
    val = list(common.load_hf_dataset(MMLU_PRO, None, "validation", streaming=False, revision=args.mmlu_revision))
    demos, seen = [], set()
    for r in sorted(val, key=lambda r: len(mmlu_question(r)) + len(mmlu_cot(r))):
        if r["category"] not in seen:
            demos.append(mmlu_question(r) + " " + mmlu_cot(r) + "\n\n")
            seen.add(r["category"])
        if len(demos) == args.shots:
            break
    return "".join(demos)


def round_robin(rows, key):
    """Interleave rows by `key` (subject / discipline) so any prefix is balanced across them."""
    by = defaultdict(list)
    for r in rows:
        by[r[key]].append(r)
    keys = sorted(by)
    for i in range(max(len(v) for v in by.values())):
        for k in keys:
            if i < len(by[k]):
                yield by[k][i]


def mmlu_pro_prompts(args):
    demos = cot_demos(args)
    test = common.load_hf_dataset(MMLU_PRO, None, "test", streaming=True, revision=args.mmlu_revision)
    for r in round_robin(test, "category"):
        yield demos + mmlu_question(r) + " Let's think step by step."


def supergpqa_prompts(args):
    try:
        rows = list(common.load_hf_dataset(SUPERGPQA, None, "train", streaming=True, revision=args.supergpqa_revision))
    except Exception as e:
        print(f"  {SUPERGPQA} unavailable ({type(e).__name__}); using the mirror {SUPERGPQA_MIRROR}")
        rows = list(common.load_hf_dataset(SUPERGPQA_MIRROR, None, "train", streaming=True, revision="main"))
    demos = cot_demos(args)
    for r in round_robin(rows, "discipline"):
        yield demos + mmlu_question(r) + " Let's think step by step."


SOURCES = {"wikitext": wikitext_prompts, "gsm8k": gsm8k_prompts, "mmlu_pro": mmlu_pro_prompts,
           "supergpqa": supergpqa_prompts}
REPOS = {"wikitext": WIKITEXT, "gsm8k": GSM8K, "mmlu_pro": MMLU_PRO, "supergpqa": SUPERGPQA}


def collect(name, tok, args):
    """Tokenised prompts for one group: WikiText is cut to --prompt_tokens, the others are kept whole
    unless longer than --max_prompt_tokens (then skipped)."""
    out, skipped = [], 0
    for text in SOURCES[name](args):
        ids = tok(text, add_special_tokens=False).input_ids
        if name == "wikitext":
            ids = ids[:args.prompt_tokens]
        elif len(ids) > args.max_prompt_tokens:
            skipped += 1
            continue
        out.append(ids)
        if len(out) == args.n_prompts:
            break
    if skipped:
        print(f"  {name}: skipped {skipped} prompts longer than {args.max_prompt_tokens} tokens")
    return out


# ---------------------------------------------------------------- clean answers
ANSWER_END = {
    "gsm8k": re.compile(r"####[ \t]*[-$]?[\d,]*\.?\d+"),
    # the letter must not start a word: "the answer is Avogadro's number" is not a marker
    "mmlu_pro": re.compile(r"[Tt]he answer is \(?[A-J]\)?(?![A-Za-z])\.?"),
    "supergpqa": re.compile(r"[Tt]he answer is \(?[A-J]\)?(?![A-Za-z])\.?"),
}
NEXT_ITEM = {
    "gsm8k": re.compile(r"\n\s*Question:"),
    "mmlu_pro": re.compile(r"\n\s*Question:"),
    "supergpqa": re.compile(r"\n\s*Question:"),
    "wikitext": re.compile(r"\n\s*(?:= )+[^\n]*?(?: =)+[ \t]*(?=\n|$)"),
}


def first_repeat(tokens, n):
    """Index where the first n-token stretch that already occurred earlier in `tokens` starts."""
    seen = set()
    for i in range(len(tokens) - n + 1):
        w = tuple(tokens[i:i + n])
        if w in seen:
            return i
        seen.add(w)
    return None


def first_copy(tokens, source, n):
    """Index where `tokens` first contains an n-token stretch that also occurs in `source`."""
    grams = {tuple(source[i:i + n]) for i in range(len(source) - n + 1)}
    for i in range(len(tokens) - n + 1):
        if tuple(tokens[i:i + n]) in grams:
            return i
    return None


def clean_answer(group, prompt, gen, tok, ngram=12, max_tokens=None):
    """Return (cut, reason): the clean answer is gen[:cut]. See the module docstring for the rules."""
    if not gen:
        return 0, "eos"
    cands = []
    # character position -> token index, via the decoded length of every prefix
    lens = [0] + [len(tok.decode(gen[:i])) for i in range(1, len(gen) + 1)]
    text = tok.decode(gen)
    end = ANSWER_END[group].search(text) if group in ANSWER_END else None
    if end:  # keep the marker: the shortest prefix whose text covers the whole match
        cands.append((next(i for i, L in enumerate(lens) if L >= end.end()), "answer_end"))
    nxt = NEXT_ITEM[group].search(text) if group in NEXT_ITEM else None
    # A next item that starts after the answer marker is already excluded by the answer_end cut.
    # Ignoring it matters when one token holds both: Qwen writes ").\n\n" as a single token, so
    # "cut before the next Question:" would land in front of ")." and drop the marker's last token.
    if nxt and not (end and nxt.start() >= end.end()):
        # drop the next item: the longest prefix whose text stops before it
        cands.append((max(i for i, L in enumerate(lens) if L <= nxt.start()), "next_item"))
    r = first_repeat(gen, ngram)
    if r is not None:
        cands.append((r, "loop"))
    if group == "wikitext":
        c = first_copy(gen, prompt, ngram)
        if c is not None:
            cands.append((c, "copy"))
    if cands:
        return min(cands)
    return len(gen), "eos" if gen[-1] == tok.eos_token_id else "max_tokens"


# ------------------------------------------------------------------ generation
@torch.no_grad()
def generate_greedy(model, tok, prompts, new_tokens, bs, device):
    """Left-padded batched greedy generation. Returns [(prompt_ids, generated_ids), ...]."""
    pad, eos = tok.pad_token_id, tok.eos_token_id
    results = []
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        rows = [prompts[i] for i in idx]
        L = max(len(r) for r in rows)
        ids = torch.full((len(rows), L), pad, dtype=torch.long)
        mask = torch.zeros((len(rows), L), dtype=torch.long)
        for j, r in enumerate(rows):
            ids[j, L - len(r):] = torch.tensor(r)
            mask[j, L - len(r):] = 1
        out = model.generate(input_ids=ids.to(device), attention_mask=mask.to(device), max_new_tokens=new_tokens,
                             do_sample=False, pad_token_id=pad, eos_token_id=eos)
        for j, i in enumerate(idx):
            gen = out[j, L:].tolist()
            if eos in gen:
                gen = gen[:gen.index(eos) + 1]
            results.append((i, prompts[i], gen))
        print(f"  generated {min(s + bs, len(order))}/{len(order)}", flush=True)
    results.sort(key=lambda x: x[0])
    return [(p, g) for _, p, g in results]


def build_group(name, pairs, tok, args, vocab):
    """Cut every answer, then store prompt + clean answer (what evaluation scores) and the raw answer."""
    seqs, starts, raw, cuts, reasons = [], [], [], [], []
    for p, g in pairs:
        cut, why = clean_answer(name, p, g, tok, args.ngram, args.new_tokens)
        seqs.append(torch.tensor(p + g[:cut], dtype=torch.long))
        starts.append(len(p) - 1)  # the first decode step reads the last prompt position
        raw.append(torch.tensor(g, dtype=torch.long))
        cuts.append(cut)
        reasons.append(why)
    clean = [g[:c] for (_, g), c in zip(pairs, cuts)]
    toks = [t for c in clean for t in c]
    counts = Counter(reasons)
    stats = {"source": REPOS[name], "prompts": len(pairs),
             "mean_prompt_tokens": sum(len(p) for p, _ in pairs) / len(pairs),
             "mean_raw_answer_tokens": sum(len(g) for _, g in pairs) / len(pairs),
             "mean_answer_tokens": len(toks) / len(pairs),
             "scored_positions": sum(max(0, len(c) - 4) for c in clean),
             "repeated_4gram_fraction_raw": sum(common.repeated_ngram_fraction(g) for _, g in pairs) / len(pairs),
             "repeated_4gram_fraction": sum(common.repeated_ngram_fraction(c) for c in clean) / len(pairs),
             "cut_reasons": {r: counts.get(r, 0) for r in REASONS}}
    if vocab is not None:
        stats["head_vocab_coverage"] = sum(t in vocab for t in toks) / max(len(toks), 1)
    return {"seqs": seqs, "starts": starts, "raw_answers": raw, "cut": cuts, "cut_reason": reasons, "stats": stats}


def samples_text(sets, tok, per_group=3):
    lines = []
    for name, s in sets.items():
        for i in range(min(per_group, len(s["seqs"]))):
            st, cut = s["starts"][i], s["cut"][i]
            prompt = s["seqs"][i][:st + 1].tolist()
            raw = s["raw_answers"][i].tolist()
            tail = tok.decode(raw[cut:])
            lines += [f"===== {name} #{i}  (clean answer {cut} tokens, cut: {s['cut_reason'][i]})", "--- prompt",
                      tok.decode(prompt), "--- clean answer", tok.decode(raw[:cut])]
            if tail:
                lines += ["--- removed tail", tail[:400] + (" ..." if len(tail) > 400 else "")]
            lines.append("")
    return "\n".join(lines)


def print_table(sets, has_vocab):
    print(f"\n{'group':<10} {'prompts':>7} {'prompt':>7} {'raw ans':>8} {'clean':>6} {'scored':>7} "
          f"{'rep raw':>8} {'rep cln':>8}" + (f" {'vocab':>7}" if has_vocab else "") + "   cut reasons")
    for n, s in sets.items():
        st = s["stats"]
        why = ", ".join(f"{k} {v}" for k, v in st["cut_reasons"].items() if v)
        print(f"{n:<10} {st['prompts']:>7} {st['mean_prompt_tokens']:>7.0f} {st['mean_raw_answer_tokens']:>8.0f} "
              f"{st['mean_answer_tokens']:>6.0f} {st['scored_positions']:>7} {st['repeated_4gram_fraction_raw']:>8.1%} "
              f"{st['repeated_4gram_fraction']:>8.1%}" + (f" {st['head_vocab_coverage']:>7.2%}" if has_vocab else "")
              + f"   {why}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", default=common.DEFAULT_MODEL_DIR)
    ap.add_argument("--out", default="data/eval_sets.pt")
    ap.add_argument("--groups", nargs="+", default=ALL_GROUPS, choices=ALL_GROUPS)
    ap.add_argument("--n_prompts", type=int, default=256, help="prompts per group")
    ap.add_argument("--new_tokens", type=int, default=256, help="maximum tokens the base model writes per prompt")
    ap.add_argument("--prompt_tokens", type=int, default=128, help="WikiText prompt length (title + heading + text)")
    ap.add_argument("--max_prompt_tokens", type=int, default=1024, help="skip longer prompts (other groups)")
    ap.add_argument("--min_words", type=int, default=40)
    ap.add_argument("--shots", type=int, default=2)
    ap.add_argument("--ngram", type=int, default=12, help="stretch length for the loop and copy rules")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--recut", action="store_true", help="only re-apply the cut rules to the existing --out file")
    ap.add_argument("--head_vocab", default="vocab/head_vocab.pt", help="if present, report its coverage per group")
    ap.add_argument("--wikitext_revision", default="main")
    ap.add_argument("--gsm8k_revision", default="main")
    ap.add_argument("--mmlu_revision", default="main")
    ap.add_argument("--supergpqa_revision", default="main")
    args = ap.parse_args(argv)

    vocab = None
    if os.path.exists(args.head_vocab):
        obj = torch.load(args.head_vocab, map_location="cpu")
        vocab = set((obj["ids"] if isinstance(obj, dict) else obj).tolist())

    if args.recut:
        tok = common.load_tokenizer(args.model_dir)
        old = torch.load(args.out, weights_only=False)
        sets = {}
        for name, s in old["sets"].items():
            if "raw_answers" in s:
                raw = [g.tolist() for g in s["raw_answers"]]
            else:  # an eval_sets.pt from before clean answers: the whole continuation is the raw answer
                raw = [seq[st + 1:].tolist() for seq, st in zip(s["seqs"], s["starts"])]
            pairs = [(seq[:st + 1].tolist(), g) for seq, st, g in zip(s["seqs"], s["starts"], raw)]
            sets[name] = build_group(name, pairs, tok, args, vocab)
        meta = old["meta"]
        meta["recut"] = {"at": common.now(), "ngram": args.ngram}
    else:
        device = common.pick_device()
        model, tok = common.load_base(args.model_dir, dtype=torch.bfloat16, device=device)
        sets = {}
        for name in args.groups:
            prompts = collect(name, tok, args)
            print(f"{name}: {len(prompts)} prompts, greedy up to {args.new_tokens} new tokens ...")
            pairs = generate_greedy(model, tok, prompts, args.new_tokens, args.bs, device)
            sets[name] = build_group(name, pairs, tok, args, vocab)
            st = sets[name]["stats"]
            print(f"  clean answers: {st['mean_answer_tokens']:.0f} tokens on average "
                  f"(raw {st['mean_raw_answer_tokens']:.0f}), {st['scored_positions']} scored positions")
        meta = {"created": common.now(), "base_model": common.model_meta(args.model_dir), "args": vars(args),
                "revisions": {n: common.dataset_revision(REPOS[n], getattr(args, f"{n.split('_')[0]}_revision", "main"))
                              for n in args.groups}}

    meta["clean_rules"] = {"ngram": args.ngram, "answer_end": {k: v.pattern for k, v in ANSWER_END.items()},
                           "next_item": {k: v.pattern for k, v in NEXT_ITEM.items()}}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"sets": sets, "meta": meta}, args.out)
    sample_path = os.path.join(os.path.dirname(args.out) or ".", "eval_samples.txt")
    with open(sample_path, "w") as f:
        f.write(samples_text(sets, tok))
    print_table(sets, vocab is not None)
    print("\nprompt / answer lengths in tokens; 'rep' = repeated 4-grams before / after cutting; "
          "'scored' = positions where 4 heads are evaluated")
    print(f"saved {args.out}; examples with the removed tails in {sample_path}")


if __name__ == "__main__":
    main()
