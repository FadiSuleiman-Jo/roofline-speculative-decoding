#!/usr/bin/env python3
"""Step 1: download the base model pinned to an exact commit, then check it loads frozen.

    python download_model.py                       # Qwen/Qwen3-1.7B-Base, latest commit, pinned
    python download_model.py --revision <sha>      # reproduce an earlier download exactly
"""
import argparse
import os
import time

import torch

import common


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=common.DEFAULT_REPO)
    ap.add_argument("--revision", default="main", help="branch, tag or commit sha")
    ap.add_argument("--out", default=common.DEFAULT_MODEL_DIR)
    ap.add_argument("--skip_download", action="store_true", help="only re-run the checks on --out")
    ap.add_argument("--skip_verify", action="store_true")
    args = ap.parse_args(argv)

    if not args.skip_download:
        from huggingface_hub import HfApi, snapshot_download

        sha = HfApi().model_info(args.repo, revision=args.revision).sha
        print(f"{args.repo} @ {args.revision} -> commit {sha}")
        t0 = time.time()
        snapshot_download(repo_id=args.repo, revision=sha, local_dir=args.out)
        common.save_json(os.path.join(args.out, "BASE_MODEL.json"),
                         {"repo": args.repo, "revision": sha, "downloaded_at": common.now()})
        print(f"downloaded to {args.out} in {time.time() - t0:.0f}s")

    if args.skip_verify:
        return
    device = common.pick_device()
    print("hardware:", common.hardware_info(device))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model, tok = common.load_base(args.out, dtype=torch.bfloat16, device=device)
    meta = common.model_meta(args.out)
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model     : {meta['repo']} @ {meta['revision']}")
    print(f"params    : {n_params / 1e9:.3f}B total, {n_train} trainable (frozen = {n_train == 0})")
    print(f"layers    : {common.num_layers(model)}, hidden size {common.hidden_size(model)}, "
          f"output vocab {common.vocab_size(model)}, tokenizer vocab {len(tok)}")
    print(f"tokens    : eos={tok.eos_token!r} ({tok.eos_token_id}), pad={tok.pad_token!r} ({tok.pad_token_id})")
    common.check_feature_path(model, tok, device)

    prompt = "Speculative decoding speeds up text generation because"
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=40,
                         do_sample=False, pad_token_id=tok.pad_token_id)
    print("greedy sample:", tok.decode(out[0], skip_special_tokens=True))
    print(f"peak GPU memory: {common.peak_mem_gib(device):.2f} GiB")


if __name__ == "__main__":
    main()
