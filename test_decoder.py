#!/usr/bin/env python3
"""Step 2: correctness tests for the speculative decoder (spec_decode.py), and a first look at its speed.

  Part A  greedy, float32: the speculative decoder must reproduce plain greedy decoding token for token
          - for every draft length k = 0..4, and with a different k per row, on a padded batch of prompts
            from all four groups (batch 8, which uses the folded attention) and on batch 1
          - with "oracle" drafts taken from the right answer (all accepted) and with 30% of them corrupted
            (frequent partial acceptance), so long accepted runs and every rejection point are exercised
          - the sampling code at temperature 1e-4 must reproduce greedy decoding too (it is deterministic there)
  Part B  the sampling rule, exactly: a toy Markov-chain "base model" (6 tokens, 4 of them in the head
          vocabulary) and fixed draft distributions, 200,000 sequences of 3 tokens through accept_sample();
          a chi-square test against the exact probabilities must pass, and the same test must FAIL for the
          common mistake of resampling a rejected position from p instead of norm(max(0, p - q))
  Part C  sampling with the real model (bfloat16): tokens 1-3 of speculative sampling (k=3) vs plain sampling,
          1,024 samples each from 2 prompts, chi-square test of homogeneity per position
  Part D  a first speed look (bfloat16, greedy): per prompt group, batch 1 and 16, k = 0..4, each prompt
          generating exactly its clean answer length; tokens/s, tokens per pass and speedup over k = 0.
          Step 3 does this properly (more prompts, repeats, profiles).

    python test_decoder.py --heads runs/night1/teacher_kl_ml/final.pt        # ~10 min -> results/decoder/
    python test_decoder.py --heads ... --skip_bench                            # tests only

Writes results/decoder/: decoder_tests.log, quick_bench.csv, decoder_meta.json
"""
import argparse
import csv
import os
import traceback
import types

import torch

import bench_baseline as bb
import spec_decode as SD


# ------------------------------------------------------------- statistics
def chi2_sf(x, df):
    """P(chi-square with df degrees of freedom > x)."""
    return float(torch.special.gammaincc(torch.tensor(df / 2, dtype=torch.float64),
                                         torch.tensor(x / 2, dtype=torch.float64)))


def chi2_gof(observed, expected, min_expected=5.0):
    """Goodness of fit; cells with expected < min_expected are pooled into one."""
    observed, expected = observed.double().flatten(), expected.double().flatten()
    small = expected < min_expected
    o = torch.cat([observed[~small], observed[small].sum()[None]]) if small.any() else observed
    e = torch.cat([expected[~small], expected[small].sum()[None]]) if small.any() else expected
    keep = e > 0
    stat = float(((o[keep] - e[keep]) ** 2 / e[keep]).sum())
    df = int(keep.sum()) - 1
    return stat, df, chi2_sf(stat, df)


def chi2_two_sample(a, b, min_expected=5.0):
    """Homogeneity test of two samples of token ids (1-D tensors); rare tokens are pooled."""
    vals = torch.cat([a, b]).unique()
    ca = torch.stack([(a == v).sum() for v in vals]).double()
    cb = torch.stack([(b == v).sum() for v in vals]).double()
    n_a, n_b = ca.sum(), cb.sum()
    tot = ca + cb
    ea, eb = tot * n_a / (n_a + n_b), tot * n_b / (n_a + n_b)
    small = (ea < min_expected) | (eb < min_expected)
    if small.any():
        ca = torch.cat([ca[~small], ca[small].sum()[None]])
        cb = torch.cat([cb[~small], cb[small].sum()[None]])
        ea = torch.cat([ea[~small], ea[small].sum()[None]])
        eb = torch.cat([eb[~small], eb[small].sum()[None]])
    keep = (ea > 0) & (eb > 0)
    stat = float(((ca - ea) ** 2 / ea + (cb - eb) ** 2 / eb)[keep].sum())
    df = int(keep.sum()) - 1
    return stat, max(df, 1), chi2_sf(stat, max(df, 1)), int(len(vals))


# ---------------------------------------------------------------- part A
def oracle(dec, ref, corrupt, seed, vocab_size):
    """Make dec draft from a reference continuation ref (B, N): drafts = the next k reference tokens,
    each replaced by a random token with probability `corrupt`."""
    g = torch.Generator(device=ref.device).manual_seed(seed)
    ref_pad = torch.cat([ref, ref[:, -1:].expand(-1, 8)], 1)

    def _propose(self, k, temperature, gen):
        idx = (self._out_len[:, None] + torch.arange(k, device=ref.device)).clamp(max=ref_pad.shape[1] - 1)
        drafts = ref_pad.gather(1, idx)
        bad = torch.rand(drafts.shape, generator=g, device=ref.device) < corrupt
        drafts = torch.where(bad, torch.randint_like(drafts, 0, vocab_size), drafts)
        return drafts, None, None

    dec._propose = types.MethodType(_propose, dec)
    return dec


@torch.no_grad()
def greedy_exactness(model, tok, heads_path, prompts, new_tokens, device, log):
    """Part A. Returns {name: (identical, total)}."""
    ids, mask = bb.left_pad(prompts, tok.pad_token_id, device)
    ref, _, _ = bb.generate_ar(model, ids, mask, new_tokens)  # Hugging Face sdpa + DynamicCache: the reference
    ref = ref.cpu()
    dec = SD.load_decoder(model, heads_path)
    res = {}

    def cmp(name, r, rows=None):
        rr = ref if rows is None else ref[rows]
        res[name] = (int((r.tokens == rr).sum()), rr.numel())
        tpp = float(r.tokens_per_pass.mean())
        log(f"  {name:<44}: {res[name][0]:>4}/{res[name][1]} tokens identical | {r.steps:>3} passes, "
            f"{tpp:.2f} tokens/pass")
        bb.free_memory(device)

    B = len(prompts)
    for k in range(dec.heads.num_heads + 1):
        cmp(f"batch {B}, k={k}", dec.generate(prompts, new_tokens, k=k))
    mixed = [i % (dec.heads.num_heads + 1) for i in range(B)]
    cmp(f"batch {B}, k per row {mixed}", dec.generate(prompts, new_tokens, k=mixed))
    for k in (0, dec.heads.num_heads):
        cmp(f"batch 1, k={k}", dec.generate(prompts[:1], new_tokens, k=k), rows=[0])
    cmp(f"batch {B}, sampling at T=1e-4, k={dec.heads.num_heads}",
        dec.generate(prompts, new_tokens, k=dec.heads.num_heads, temperature=1e-4, seed=0))
    for corrupt in (0.0, 0.3):
        # same heads object: in float32 each extra copy of the heads + head vocabulary costs ~0.5 GB
        od = oracle(SD.SpecDecoder(model, dec.heads, dec.vocab, dec.extra_layers), ref.to(device), corrupt, seed=1,
                    vocab_size=len(tok))
        cmp(f"batch {B}, oracle drafts ({corrupt:.0%} corrupted), k=4", od.generate(prompts, new_tokens, k=4))
        del od
    if device.type == "cuda":
        log(f"  (peak GPU memory in a test: {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB)")
    return res


# ---------------------------------------------------------------- part B
def toy_chain_test(n=200_000, V=6, n_sub=4, k=3, length=3, seed=0, residual=True, device="cpu"):
    """Speculative sampling through accept_sample() with a Markov-chain base model P (V x V) and fixed
    draft distributions Q (k x n_sub) over the first n_sub tokens. Returns (chi2, df, p) of the first
    `length` generated tokens against their exact probabilities."""
    g = torch.Generator(device=device).manual_seed(seed)
    P = torch.rand(V, V, generator=g, device=device) ** 2 + 0.05
    P = P / P.sum(1, keepdim=True)
    Q = torch.rand(k, n_sub, generator=g, device=device) + 0.1
    Q = Q / Q.sum(1, keepdim=True)
    sub_ids = torch.arange(n_sub, device=device)
    x0 = 0
    out = torch.zeros(n, length + k + 1, dtype=torch.long, device=device)
    nxt = torch.multinomial(P[x0].expand(n, V), 1, generator=g).squeeze(1)  # the prompt pass's token
    out[:, 0] = nxt
    out_len = torch.ones(n, dtype=torch.long, device=device)
    ar = torch.arange(k + 1, device=device)
    rows = torch.arange(n, device=device)[:, None]
    while int(out_len.min()) < length:
        draft_sub = torch.multinomial(Q, n, replacement=True, generator=g).T            # (n, k)
        drafts = sub_ids[draft_sub]
        inp = torch.cat([nxt[:, None], drafts], 1)                                    # (n, k+1)
        logits = P[inp].log()                                                         # (n, k+1, V)
        a, emitted, nxt = SD.accept_sample(logits, drafts, Q.expand(n, k, n_sub), draft_sub, sub_ids, None, 1.0, g,
                                           residual=residual)
        out[rows, (out_len[:, None] + ar).clamp(max=out.shape[1] - 1)] = emitted
        out_len = out_len + a + 1
    x = out[:, :length]
    flat = torch.zeros(V ** length, dtype=torch.long, device=device)
    code = sum(x[:, i] * V ** (length - 1 - i) for i in range(length))
    flat.index_add_(0, code, torch.ones_like(code))
    exp = torch.ones(V ** length, dtype=torch.float64, device=device) * n
    for c in range(V ** length):
        prev, digits = x0, [(c // V ** (length - 1 - i)) % V for i in range(length)]
        for d in digits:
            exp[c] *= float(P[prev, d])
            prev = d
    return chi2_gof(flat.cpu(), exp.cpu())


# ---------------------------------------------------------------- part C
@torch.no_grad()
def sampling_vs_plain(dec, prompt, n_rows, runs, k, temperature, positions=3, seed=0):
    """Tokens 1..positions of speculative sampling vs plain sampling. Returns [(chi2, df, p, distinct), ...]."""
    spec, plain = [], []
    for r in range(runs):
        spec.append(dec.generate([prompt] * n_rows, positions, k=k, temperature=temperature, seed=seed + 2 * r).tokens)
        plain.append(dec.generate([prompt] * n_rows, positions, k=0, temperature=temperature,
                                  seed=seed + 2 * r + 1).tokens)
    spec, plain = torch.cat(spec), torch.cat(plain)
    return [chi2_two_sample(spec[:, j], plain[:, j]) for j in range(positions)]


# ---------------------------------------------------------------- part D
@torch.no_grad()
def quick_bench(dec, sets, groups, ks, batch_sizes, n_single, max_new, clock, log, offline=None):
    rows = []
    for g in groups:
        s = sets[g]
        prompts = [seq[:st + 1].tolist() for seq, st in zip(s["seqs"], s["starts"])]
        lens = [min(max(int(c), 8), max_new) for c in s["cut"]]
        for B in batch_sizes:
            n = len(prompts)
            jobs = [[i % n] for i in range(n_single)] if B == 1 else [[i % n for i in range(B)]]
            dec.generate([prompts[i] for i in jobs[0]], 8, k=max(ks))  # warm-up
            base = None
            for k in ks:
                tok, ms, passes, tpp_sum = 0, 0.0, 0, 0.0
                for job in jobs:
                    r = dec.generate([prompts[i] for i in job], [lens[i] for i in job], k=k, clock=clock)
                    tok += sum(r.lengths)
                    ms += r.total_ms
                    passes += r.steps
                    tpp_sum += float(r.tokens_per_pass.mean()) * len(job)
                tps = tok / (ms / 1000)
                base = tps if k == 0 else base
                tpp = tpp_sum / sum(len(j) for j in jobs)
                off = offline.get((g, k)) if offline else None
                rows.append(dict(group=g, batch=B, k=k, prompts=sum(len(j) for j in jobs), tokens=tok, passes=passes,
                                 tokens_per_pass=round(tpp, 3), offline_tokens_per_pass=off, ms=round(ms, 1),
                                 tokens_per_s=round(tps, 1), speedup=round(tps / base, 3)))
                log(f"  {g:<9} batch {B:>2} k={k}: {tps:7.1f} tokens/s | {tpp:.2f} tokens/pass"
                    + (f" (offline evaluation {off:.2f})" if off else "") + f" | speedup {tps / base:.2f}x")
    return rows


def load_offline(path, variant):
    """tokens per pass from eval_heads.py (offline, greedy) per (group, k), if available."""
    if not path or not os.path.exists(path):
        return {}
    out = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r["variant"] == variant and r["set"].startswith("gen_"):
                for k in range(5):
                    if f"tps_{k}" in r:
                        out[(r["set"][4:], k)] = float(r[f"tps_{k}"])
    return out


# ----------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", default=bb.DEFAULT_MODEL_DIR)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--heads", default="runs/night1/teacher_kl_ml/final.pt")
    ap.add_argument("--out", default="results/decoder")
    ap.add_argument("--offline_eval", default="results/eval_clean/eval.csv", help="eval_heads.py output, for comparison")
    ap.add_argument("--new_tokens", type=int, default=48, help="tokens per row in the exactness tests")
    ap.add_argument("--toy_n", type=int, default=200_000)
    ap.add_argument("--sample_rows", type=int, default=256)
    ap.add_argument("--sample_runs", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--bench_ks", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--bench_batch", type=int, nargs="+", default=[1, 16])
    ap.add_argument("--bench_single", type=int, default=4, help="prompts per group at batch 1")
    ap.add_argument("--bench_max_new", type=int, default=128)
    ap.add_argument("--skip_bench", action="store_true")
    ap.add_argument("--mem_cap_gib", type=float, default=None)
    ap.add_argument("--mem_reserve_gib", type=float, default=0.5)
    args = ap.parse_args(argv)
    try:
        _main(args)
    except SystemExit:
        raise  # failed checks: already reported in the log
    except BaseException as e:
        if os.path.isdir(args.out):
            with open(os.path.join(args.out, "decoder_tests.log"), "a") as fh:
                what = ("OUT OF GPU MEMORY" if isinstance(e, torch.cuda.OutOfMemoryError) else
                        "INTERRUPTED (Ctrl+C)" if isinstance(e, KeyboardInterrupt) else "ERROR")
                fh.write(f"\n{what} ({type(e).__name__}):\n" + traceback.format_exc())
        raise


def _main(args):
    os.makedirs(args.out, exist_ok=True)
    if os.path.exists(os.path.join(args.out, "decoder_tests.log")):
        os.remove(os.path.join(args.out, "decoder_tests.log"))
    log = bb.Logger(os.path.join(args.out, "decoder_tests.log"))
    device = bb.pick_device()
    clock = bb.Clock(device)
    hw = bb.hardware_info(device)
    hw["memory"] = bb.cap_gpu_memory(device, args.mem_cap_gib, args.mem_reserve_gib)
    log(f"===== {bb.now()}  test_decoder.py  heads={args.heads}\nhardware: {hw}")
    meta = {"created": bb.now(), "hardware": hw, "base_model": bb.model_meta(args.model_dir), "args": vars(args)}
    sets = torch.load(os.path.join(args.data_dir, "eval_sets.pt"), weights_only=False)["sets"]
    groups = list(sets)
    prompts = [sets[g]["seqs"][i][:sets[g]["starts"][i] + 1].tolist() for g in groups for i in range(2)]
    checks = {}

    # ---- Part A
    log(f"\nPart A: greedy decoding, float32: speculative == plain, token for token ({len(prompts)} prompts, "
        f"{args.new_tokens} tokens each)")
    model, tok = bb.load_base(args.model_dir, torch.float32, device)
    exact = greedy_exactness(model, tok, args.heads, prompts, args.new_tokens, device, log)
    checks["greedy_exact"] = all(s == t for s, t in exact.values())
    meta["greedy"] = exact
    log("  -> " + ("PASSED" if checks["greedy_exact"] else "FAILED"))
    del model
    bb.free_memory(device)

    # ---- Part B
    log(f"\nPart B: the sampling rule on a toy Markov chain ({args.toy_n:,} sequences of 3 tokens, chi-square)")
    good = toy_chain_test(n=args.toy_n, residual=True)
    bad = toy_chain_test(n=args.toy_n, residual=False)
    log(f"  correct rule (residual norm(max(0, p-q)))  : chi2 {good[0]:8.1f}, df {good[1]}, p = {good[2]:.3f}")
    log(f"  common mistake (resample from p)           : chi2 {bad[0]:8.1f}, df {bad[1]}, p = {bad[2]:.2e}")
    checks["toy_sampling"] = good[2] > 0.001 and bad[2] < 1e-6
    meta["toy"] = {"correct": good, "mistake": bad}
    log("  -> " + ("PASSED: the correct rule fits, the mistake is detected" if checks["toy_sampling"] else "FAILED"))

    # ---- Part C
    model, tok = bb.load_base(args.model_dir, torch.bfloat16, device)
    dec = SD.load_decoder(model, args.heads)
    n = args.sample_rows * args.sample_runs
    log(f"\nPart C: sampling with the model (bfloat16, T={args.temperature}): speculative k=3 vs plain, "
        f"{n} samples each, tokens 1-3")
    short = [sets[g]["seqs"][0][:sets[g]["starts"][0] + 1].tolist()[-64:] for g in groups[:2]]
    pvals = []
    for gi, pr in enumerate(short):
        res = sampling_vs_plain(dec, pr, args.sample_rows, args.sample_runs, 3, args.temperature, seed=100 * gi)
        for j, (stat, df, p, distinct) in enumerate(res):
            pvals.append(p)
            log(f"  {groups[gi]:<9} prompt, token {j + 1}: chi2 {stat:7.1f}, df {df:>3}, p = {p:.3f} "
                f"({distinct} distinct tokens)")
    alpha = 0.001 / len(pvals)
    checks["model_sampling"] = min(pvals) > alpha
    meta["model_sampling_p"] = pvals
    log("  -> " + ("PASSED" if checks["model_sampling"] else "FAILED")
        + f" (smallest p = {min(pvals):.3f}; fails below {alpha:.1e}, i.e. 0.001 split over {len(pvals)} tests)")

    # ---- Part D
    if not args.skip_bench:
        log(f"\nPart D: first speed look (bfloat16, greedy, each prompt generates its clean answer length, "
            f"at most {args.bench_max_new} tokens)")
        offline = load_offline(args.offline_eval, os.path.basename(os.path.dirname(args.heads)))
        rows = quick_bench(dec, sets, groups, args.bench_ks, args.bench_batch, args.bench_single, args.bench_max_new,
                           clock, log, offline)
        with open(os.path.join(args.out, "quick_bench.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        meta["quick_bench"] = rows
        log("\n  best k per group and batch size:")
        for g in groups:
            for B in args.bench_batch:
                rr = [r for r in rows if r["group"] == g and r["batch"] == B]
                best = max(rr, key=lambda r: r["speedup"])
                log(f"    {g:<9} batch {B:>2}: k={best['k']} -> {best['speedup']:.2f}x")
    meta["checks"] = checks
    bb.save_json(os.path.join(args.out, "decoder_meta.json"), meta)
    log("\nchecks: " + ", ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in checks.items()))
    log(f"wrote {args.out}/: decoder_tests.log" + ("" if args.skip_bench else ", quick_bench.csv") + ", decoder_meta.json")
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
