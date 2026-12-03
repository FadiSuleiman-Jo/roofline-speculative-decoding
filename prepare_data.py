#!/usr/bin/env python3
"""Step 2: tokenise the head-training mixture with the base model's tokenizer.

Mixture (all TRAIN splits, so the test prompts used for evaluation stay unseen):
  FineWeb-Edu (sample-10BT)      general educational prose   (--fineweb_tokens, default 20M)
  WikiText-103 train             encyclopedic prose          (--wikitext_tokens, default 3M)
  GSM8K train (Question/Answer)  math word problems          (--gsm8k_epochs, default 2 passes ~3M)
plus a held-out FineWeb-Edu slice for validation (--val_tokens, default 1M).

Writes data/train.bin and data/val.bin (uint32, documents separated by EOS) and data/meta.json.
"""
import argparse
import os
import re
import shutil

import numpy as np

import common

FINEWEB = "HuggingFaceFW/fineweb-edu"
WIKITEXT = "Salesforce/wikitext"
GSM8K = "openai/gsm8k"


class TokenWriter:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "wb")
        self.n = 0

    def add(self, docs):
        if not docs:
            return
        arr = np.concatenate([np.asarray(d, dtype=np.uint32) for d in docs])
        self.f.write(arr.tobytes())
        self.n += arr.size

    def close(self):
        self.f.close()


def batched(it, n):
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf


def encode(tok, texts, eos):
    ids = tok(texts, add_special_tokens=False)["input_ids"]
    return [x + [eos] for x in ids]


def wikitext_articles(rows):
    """WikiText rows are lines; top-level titles look like '= Title ='."""
    title = re.compile(r"^= [^=].* =$")
    buf = []
    for row in rows:
        line = row["text"].strip()
        if title.match(line) and buf:
            yield "\n".join(buf)
            buf = []
        if line:
            buf.append(line)
    if buf:
        yield "\n".join(buf)


def gsm8k_doc(row):
    return f"Question: {row['question']}\nAnswer: {row['answer']}"


def progress(name, n, target, last):
    step = max(1, target // 10)
    if n // step > last // step:
        print(f"  {name}: {common.fmt_count(n)} / {common.fmt_count(target)} tokens", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", default=common.DEFAULT_MODEL_DIR)
    ap.add_argument("--out", default="data")
    ap.add_argument("--fineweb_tokens", default="20M")
    ap.add_argument("--val_tokens", default="1M")
    ap.add_argument("--wikitext_tokens", default="3M")
    ap.add_argument("--gsm8k_epochs", type=int, default=2)
    ap.add_argument("--fineweb_config", default="sample-10BT")
    ap.add_argument("--fineweb_revision", default="main")
    ap.add_argument("--wikitext_revision", default="main")
    ap.add_argument("--gsm8k_revision", default="main")
    ap.add_argument("--val_every", type=int, default=20, help="every Nth FineWeb document goes to validation")
    ap.add_argument("--batch_docs", type=int, default=256)
    args = ap.parse_args(argv)

    fw_target = common.parse_count(args.fineweb_tokens)
    val_target = common.parse_count(args.val_tokens)
    wt_target = common.parse_count(args.wikitext_tokens)
    os.makedirs(args.out, exist_ok=True)
    tok = common.load_tokenizer(args.model_dir)
    eos = tok.eos_token_id
    print(f"tokenizer: {args.model_dir} (eos {tok.eos_token!r} = {eos}, vocab {len(tok)})")
    parts = []

    # FineWeb-Edu: train + held-out validation documents
    print(f"FineWeb-Edu ({args.fineweb_config}) ...")
    ds = common.load_hf_dataset(FINEWEB, args.fineweb_config, "train", streaming=True, revision=args.fineweb_revision)
    fw = TokenWriter(os.path.join(args.out, "part_fineweb.bin"))
    val = TokenWriter(os.path.join(args.out, "val.bin"))
    doc_i, fw_docs, val_docs = 0, 0, 0
    for texts in batched((r["text"] for r in ds), args.batch_docs):
        to_train, to_val = [], []
        for ids in encode(tok, texts, eos):
            if doc_i % args.val_every == 0 and val.n + sum(map(len, to_val)) < val_target:
                to_val.append(ids)
            elif fw.n + sum(map(len, to_train)) < fw_target:
                to_train.append(ids)
            doc_i += 1
        last = fw.n
        fw.add(to_train)
        val.add(to_val)
        fw_docs += len(to_train)
        val_docs += len(to_val)
        progress("fineweb", fw.n, fw_target, last)
        if fw.n >= fw_target and val.n >= val_target:
            break
    fw.close()
    val.close()
    parts.append(fw.path)

    # WikiText-103 train articles
    print("WikiText-103 train ...")
    ds = common.load_hf_dataset(WIKITEXT, "wikitext-103-raw-v1", "train", streaming=True, revision=args.wikitext_revision)
    wt = TokenWriter(os.path.join(args.out, "part_wikitext.bin"))
    wt_docs = 0
    if wt_target > 0:
        for texts in batched(wikitext_articles(ds), 64):
            last = wt.n
            enc = encode(tok, texts, eos)
            wt.add(enc)
            wt_docs += len(enc)
            progress("wikitext", wt.n, wt_target, last)
            if wt.n >= wt_target:
                break
    wt.close()
    parts.append(wt.path)

    # GSM8K train, in the same "Question: ...\nAnswer:" format as the evaluation prompts
    print("GSM8K train ...")
    gs = TokenWriter(os.path.join(args.out, "part_gsm8k.bin"))
    gs_docs = 0
    if args.gsm8k_epochs > 0:
        rows = list(common.load_hf_dataset(GSM8K, "main", "train", streaming=False, revision=args.gsm8k_revision))
        enc = []
        for texts in batched([gsm8k_doc(r) for r in rows], 512):
            enc.extend(encode(tok, texts, eos))
        for _ in range(args.gsm8k_epochs):
            gs.add(enc)
        gs_docs = len(enc)
        print(f"  gsm8k: {len(rows)} problems x {args.gsm8k_epochs} = {common.fmt_count(gs.n)} tokens")
    gs.close()
    parts.append(gs.path)

    train_path = os.path.join(args.out, "train.bin")
    with open(train_path, "wb") as out:
        for p in parts:
            with open(p, "rb") as f:
                shutil.copyfileobj(f, out, 1 << 24)
            os.remove(p)

    meta = {
        "created": common.now(),
        "tokenizer": common.model_meta(args.model_dir),
        "eos_id": eos,
        "dtype": "uint32",
        "train_tokens": fw.n + wt.n + gs.n,
        "val_tokens": val.n,
        "sources": {
            "fineweb_edu": {"repo": FINEWEB, "config": args.fineweb_config, "split": "train", "tokens": fw.n,
                            "docs": fw_docs, "revision": common.dataset_revision(FINEWEB, args.fineweb_revision)},
            "fineweb_edu_val": {"tokens": val.n, "docs": val_docs, "rule": f"every {args.val_every}th document"},
            "wikitext103": {"repo": WIKITEXT, "config": "wikitext-103-raw-v1", "split": "train", "tokens": wt.n,
                            "docs": wt_docs, "revision": common.dataset_revision(WIKITEXT, args.wikitext_revision)},
            "gsm8k": {"repo": GSM8K, "config": "main", "split": "train", "tokens": gs.n, "docs": gs_docs,
                      "epochs": args.gsm8k_epochs, "revision": common.dataset_revision(GSM8K, args.gsm8k_revision)},
        },
    }
    common.save_json(os.path.join(args.out, "meta.json"), meta)
    total = meta["train_tokens"]
    print(f"\ntrain.bin: {common.fmt_count(total)} tokens  (fineweb {fw.n / total:.0%}, wikitext {wt.n / total:.0%}, "
          f"gsm8k {gs.n / total:.0%})")
    print(f"val.bin  : {common.fmt_count(val.n)} tokens")
    print(f"meta     : {os.path.join(args.out, 'meta.json')}")


if __name__ == "__main__":
    main()
