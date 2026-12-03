#!/usr/bin/env python3
"""Step 5: train several head variants (teaching methods) on ONE frozen base forward pass.

Every micro-batch runs the base model once (no gradients) and feeds the same hidden states to all
variants, so 4 variants cost far less than 4 separate runs. Each variant has its own heads,
optimizer and learning-rate schedule:

  raw_ce         cross-entropy on the real text token at t+1+k              (Medusa-1)
  self_ce        cross-entropy on the base model's own greedy token          (hard self-distillation)
  teacher_kl     KL to the base model's next-token distribution              (soft distillation, Hydra++)
  teacher_kl_ml  teacher_kl, input fused from 3 depths of the base model     (EAGLE-3-style features)
  teacher_kl_deep (optional) teacher_kl with 2 residual blocks per head

Evaluation (step 0, every --eval_every steps, and at the end), per variant and prompt group:
  agree_k   head k's greedy guess equals the base model's greedy token
  alpha_k   sum_v min(p, q): acceptance probability of head k's draft in sampling mode (T=1)
  chain_k   heads 1..k all correct            (greedy acceptance of a k-token draft)
  tps_k     1 + chain_1 + ... + chain_k       (tokens per verification pass with draft length k)

    python train_heads.py --smoke                         # ~15 steps: speed, memory, projected time
    python train_heads.py --out runs/night1 --max_tokens 20M --time_budget_hours 9
    python train_heads.py --out runs/night1 --resume      # continue after a stop or crash
"""
import argparse
import csv
import math
import os
import signal
import time

import torch
import torch.nn.functional as F

import common
import heads as H


# ---------------------------------------------------------------------------- setup
def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", default=common.DEFAULT_MODEL_DIR)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--head_vocab", default="vocab/head_vocab.pt", help="path, or 'full' for the whole vocabulary")
    ap.add_argument("--variants", nargs="+", default=H.DEFAULT_VARIANTS, choices=list(H.VARIANTS))
    ap.add_argument("--num_heads", type=int, default=4)
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--micro_bs", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min_lr_ratio", type=float, default=0.1)
    ap.add_argument("--warmup_steps", type=int, default=50)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--head_decay", type=float, default=0.8, help="loss weight of head k is head_decay**(k-1)")
    ap.add_argument("--max_tokens", default="20M", help="training tokens (each token is seen by every variant)")
    ap.add_argument("--max_steps", type=int, default=0, help="override --max_tokens with a step count")
    ap.add_argument("--time_budget_hours", type=float, default=0, help="stop cleanly after this long (0 = no limit)")
    ap.add_argument("--stop_at_step", type=int, default=0, help="stop cleanly at this step (resume later with --resume)")
    ap.add_argument("--chunk", type=int, default=1024, help="positions per loss chunk (lower it if memory runs out)")
    ap.add_argument("--logit_chunk", type=int, default=1024, help="positions per full-vocabulary logits chunk")
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--save_every", type=int, default=100)
    ap.add_argument("--eval_heldout_blocks", type=int, default=32)
    ap.add_argument("--eval_gen_prompts", type=int, default=128, help="prompts per generated group used in evaluation")
    ap.add_argument("--eval_bs", type=int, default=8)
    ap.add_argument("--skip_eval0", action="store_true")
    ap.add_argument("--out", default="runs/main")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="short run to measure speed and memory, then stop")
    args = ap.parse_args(argv)
    if args.smoke:
        if args.out == "runs/main":
            args.out = "runs/smoke"
        args.max_steps = args.max_steps or 15
        args.log_every = 1
        args.eval_every = 10 ** 9
        args.save_every = 10 ** 9
        args.eval_heldout_blocks = min(args.eval_heldout_blocks, 4)
        args.eval_gen_prompts = min(args.eval_gen_prompts, 8)
    return args


class Variant:
    def __init__(self, name, spec, d, args, total_steps, device):
        self.name, self.spec = name, spec
        self.loss = spec["loss"]
        self.multi_layer = spec["multi_layer"]
        self.module = H.MTPHeads(d, args.num_heads, spec["head_layers"], spec["multi_layer"]).to(device)
        params = [p for p in self.module.parameters() if p.requires_grad]
        self.n_params = sum(p.numel() for p in params)
        fused = device.type == "cuda"
        self.opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay,
                                     fused=fused)
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda s: common.cosine_with_warmup(s, total_steps, args.warmup_steps, args.min_lr_ratio))
        self.best = -1.0
        self.reset_stats(args.num_heads, device)

    def reset_stats(self, K, device):
        self.loss_sum = torch.zeros((), device=device)
        self.agree = torch.zeros(K, device=device)
        self.count = torch.zeros(K, device=device)
        self.micro = 0


# ------------------------------------------------------------------------- training
def train_micro(args, base, vocab, variants, ids, extra_ids, device, amp):
    """One micro-batch: one base forward, then loss + backward for every variant."""
    K = args.num_heads
    need_teacher = any(v.loss == "kl" for v in variants)
    need_extras = any(v.multi_layer for v in variants)
    f = common.base_features(base, ids, extra_ids if need_extras else (), vocab.ids, need_teacher, args.logit_chunk)
    B, L = ids.shape
    data_sub = vocab.to_sub(ids)              # real text tokens, as head-vocabulary indices (-1 = not in it)
    greedy_sub = vocab.to_sub(f["greedy"])    # base greedy tokens, same mapping

    outs, leaves = {}, {}
    with amp:
        for v in variants:
            outs[v.name] = v.module(f["h"], f["extras"] if v.multi_layer else None)
    for v in variants:
        leaves[v.name] = [o.detach().requires_grad_(True) for o in outs[v.name]]

    for k in range(1, K + 1):
        n_pos = L - 1 - k                      # positions t = 0 .. L-2-k have a target
        if n_pos <= 0:
            continue
        wk = args.head_decay ** (k - 1)
        tgt_data = data_sub[:, 1 + k:]         # token t+1+k
        tgt_greedy = greedy_sub[:, k:L - 1]    # base greedy prediction at position t+k (= its token t+1+k)
        greedy_full = f["greedy"][:, k:L - 1]
        n_all = B * n_pos
        n_data = (tgt_data >= 0).sum().clamp(min=1)       # tensors: no GPU->CPU sync
        n_greedy = (tgt_greedy >= 0).sum().clamp(min=1)
        for b in range(B):
            for t0 in range(0, n_pos, args.chunk):
                t1 = min(n_pos, t0 + args.chunk)
                logp_t = p_t = None
                if need_teacher:
                    logp_t = F.log_softmax(f["teacher"][b, k + t0:k + t1].float(), dim=-1)
                    p_t = logp_t.exp()
                for v in variants:
                    x = leaves[v.name][k - 1][b, t0:t1]
                    logits = vocab.logits(x).float()
                    logq = F.log_softmax(logits, dim=-1)
                    if v.loss == "kl":
                        loss = (p_t * (logp_t - logq)).sum() / n_all
                    elif v.loss == "ce_data":
                        loss = F.nll_loss(logq, tgt_data[b, t0:t1], ignore_index=-1, reduction="sum") / n_data
                    else:  # ce_greedy
                        loss = F.nll_loss(logq, tgt_greedy[b, t0:t1], ignore_index=-1, reduction="sum") / n_greedy
                    (loss * (wk / args.grad_accum)).backward()
                    with torch.no_grad():
                        v.loss_sum += loss.detach() * wk
                        pred = vocab.to_full(logits.argmax(-1))
                        v.agree[k - 1] += (pred == greedy_full[b, t0:t1]).sum()
                        v.count[k - 1] += t1 - t0
                    del logits, logq, loss
    for v in variants:
        grads = [lf.grad if lf.grad is not None else torch.zeros_like(lf) for lf in leaves[v.name]]
        torch.autograd.backward(outs[v.name], grads)
        v.micro += 1
    return B * L


# ----------------------------------------------------------------------- evaluation
def build_eval_sets(args, pad_id):
    """Each set: list of batches (ids (B,Lmax) right-padded, lengths (B,), starts (B,))."""
    sets = {}
    val = common.TokenBlocks(os.path.join(args.data_dir, "val.bin"), args.seq_len).sequential(args.eval_heldout_blocks)
    sets["heldout"] = [(val[s:s + args.eval_bs], torch.full((min(args.eval_bs, val.shape[0] - s),), args.seq_len),
                        torch.zeros(min(args.eval_bs, val.shape[0] - s), dtype=torch.long))
                       for s in range(0, val.shape[0], args.eval_bs)]
    path = os.path.join(args.data_dir, "eval_sets.pt")
    if os.path.exists(path):
        for name, s in torch.load(path, weights_only=False)["sets"].items():
            items = sorted(zip(s["seqs"][:args.eval_gen_prompts], s["starts"][:args.eval_gen_prompts]),
                           key=lambda x: x[0].numel())
            batches = []
            for i in range(0, len(items), args.eval_bs):
                chunk = items[i:i + args.eval_bs]
                Lmax = max(x.numel() for x, _ in chunk)
                ids = torch.full((len(chunk), Lmax), pad_id, dtype=torch.long)
                for j, (x, _) in enumerate(chunk):
                    ids[j, :x.numel()] = x
                batches.append((ids, torch.tensor([x.numel() for x, _ in chunk]),
                                torch.tensor([st for _, st in chunk])))
            sets[f"gen_{name}"] = batches
    return sets


@torch.no_grad()
def evaluate(args, base, vocab, variants, sets, extra_ids, device, amp):
    """Teacher-forced acceptance statistics. Right padding is safe: causal attention never
    lets a real token see the pads that follow it, and padded positions are never scored."""
    K = args.num_heads
    need_extras = any(v.multi_layer for v in variants)
    results = {}
    for set_name, batches in sets.items():
        acc = {v.name: dict(agree=torch.zeros(K, device=device), chain=torch.zeros(K, device=device),
                            alpha=torch.zeros(K, dtype=torch.float64, device=device)) for v in variants}
        n = 0
        for ids, lens, starts in batches:
            ids = ids.to(device)
            f = common.base_features(base, ids, extra_ids if need_extras else (), vocab.ids, True, args.logit_chunk)
            outs = {}
            with amp:
                for v in variants:
                    outs[v.name] = v.module(f["h"], f["extras"] if v.multi_layer else None)
            for b in range(ids.shape[0]):
                s, e = int(starts[b]), int(lens[b]) - 1 - K   # draft positions t = s..e (all K targets exist)
                if e < s:
                    continue
                n += e - s + 1
                p_rows = [(f["teacher"][b, s + k:e + 1 + k].float() - f["lse"][b, s + k:e + 1 + k, None]).exp()
                          for k in range(1, K + 1)]
                g_rows = [f["greedy"][b, s + k:e + 1 + k] for k in range(1, K + 1)]
                for v in variants:
                    chain = torch.ones(e - s + 1, dtype=torch.bool, device=device)
                    for k in range(1, K + 1):
                        logits = vocab.logits(outs[v.name][k - 1][b, s:e + 1]).float()
                        match = vocab.to_full(logits.argmax(-1)) == g_rows[k - 1]
                        chain &= match
                        a = acc[v.name]
                        a["agree"][k - 1] += match.sum()
                        a["chain"][k - 1] += chain.sum()
                        a["alpha"][k - 1] += torch.minimum(p_rows[k - 1], logits.softmax(-1)).sum().double()
        for v in variants:
            a = acc[v.name]
            agree = (a["agree"] / max(n, 1)).tolist()
            chain = (a["chain"] / max(n, 1)).tolist()
            alpha = (a["alpha"] / max(n, 1)).tolist()
            tps = [1.0 + sum(chain[:k]) for k in range(K + 1)]
            tps_alpha = [1.0 + sum(math.prod(alpha[:i + 1]) for i in range(k)) for k in range(K + 1)]
            results.setdefault(v.name, {})[set_name] = dict(n=n, agree=agree, chain=chain, alpha=alpha,
                                                            tps=tps, tps_alpha=tps_alpha)
    return results


def score_of(res):
    """Model-selection score: mean greedy tokens per pass over the generated prompt groups."""
    gens = [r["tps"][-1] for name, r in res.items() if name.startswith("gen_")]
    if not gens:
        gens = [res["heldout"]["tps"][-1]]
    return sum(gens) / len(gens)


def write_eval(args, results, step, tokens, log):
    K = args.num_heads
    path = os.path.join(args.out, "eval.csv")
    fields = (["step", "tokens", "variant", "set", "n"] + [f"agree_{k}" for k in range(1, K + 1)]
              + [f"chain_{k}" for k in range(1, K + 1)] + [f"alpha_{k}" for k in range(1, K + 1)]
              + [f"tps_{k}" for k in range(0, K + 1)] + ["tps_alpha"])
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(fields)
        for vname, per in results.items():
            for sname, r in per.items():
                w.writerow([step, tokens, vname, sname, r["n"]] + [f"{x:.5f}" for x in r["agree"]]
                           + [f"{x:.5f}" for x in r["chain"]] + [f"{x:.5f}" for x in r["alpha"]]
                           + [f"{x:.4f}" for x in r["tps"]] + [f"{r['tps_alpha'][-1]:.4f}"])
    sets = list(next(iter(results.values())).keys())
    width = 6 * K + 8
    log(f"eval @ step {step} ({common.fmt_count(tokens)} tokens). Per group: heads 1..{K} agreeing with the base "
        f"model's greedy token, then greedy tokens per pass with all {K} heads")
    log(f"{'variant':<16}" + "".join(f"  {s:<{width}}" for s in sets))
    for vname, per in results.items():
        cells = []
        for s in sets:
            r = per[s]
            agree = "/".join(f"{x:.2f}"[1:] if x < 1 else "1.0" for x in r["agree"])
            cells.append(f"{agree}  {r['tps'][-1]:.2f}")
        log(f"{vname:<16}" + "".join(f"  {c:<{width}}" for c in cells))


# ---------------------------------------------------------------------- checkpoints
def ckpt_path(args):
    return os.path.join(args.out, "ckpt_latest.pt")


def save_ckpt(args, variants, step, tokens, train_time, stopped_reason=None):
    state = {
        "step": step, "tokens": tokens, "train_time": train_time, "args": vars(args),
        "stopped_reason": stopped_reason,
        "variants": {v.name: {"model": v.module.state_dict(), "opt": v.opt.state_dict(),
                              "sched": v.sched.state_dict(), "best": v.best} for v in variants},
        "rng": torch.get_rng_state(),
    }
    tmp = ckpt_path(args) + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, ckpt_path(args))


def export_heads(args, v, vocab_ids, base_meta, extra_ids, tag, step, tokens, metrics):
    d = os.path.join(args.out, v.name)
    os.makedirs(d, exist_ok=True)
    H.save_heads(os.path.join(d, f"{tag}.pt"), v.module, v.name, v.spec, vocab_ids, base_meta,
                 extra_ids if v.multi_layer else [],
                 extra={"step": step, "tokens_seen": tokens, "metrics": metrics, "head_decay": args.head_decay})


# ----------------------------------------------------------------------------- main
def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    log = common.Logger(os.path.join(args.out, "train.log"))
    device = common.pick_device()
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats(device)
    amp = torch.autocast(device_type=device.type, dtype=torch.bfloat16)

    log(f"\n===== {common.now()}  train_heads.py  out={args.out}  {'(smoke test)' if args.smoke else ''}")
    hw = common.hardware_info(device)
    log(f"hardware: {hw}")
    base, tok = common.load_base(args.model_dir, dtype=torch.bfloat16, device=device)
    base_meta = common.model_meta(args.model_dir)
    fingerprint = common.weight_fingerprint(base)
    common.check_feature_path(base, tok, device, log)
    d, n_layers = common.hidden_size(base), common.num_layers(base)
    extra_ids = H.extra_layer_ids(n_layers) if any(H.VARIANTS[n]["multi_layer"] for n in args.variants) else []

    sub_ids = H.load_head_vocab(args.head_vocab)
    vocab = H.HeadVocab(base.get_output_embeddings(), sub_ids)
    log(f"base: {base_meta['repo']} @ {base_meta['revision']} | {n_layers} layers, d={d}, frozen")
    log(f"head vocabulary: {vocab.size:,} of {vocab.full_size:,} tokens ({args.head_vocab})")

    train = common.TokenBlocks(os.path.join(args.data_dir, "train.bin"), args.seq_len, seed=args.seed)
    tokens_per_step = args.micro_bs * args.grad_accum * args.seq_len
    total_steps = args.max_steps or math.ceil(common.parse_count(args.max_tokens) / tokens_per_step)
    log(f"data: {common.fmt_count(train.n_blocks * args.seq_len)} training tokens available; "
        f"{total_steps} steps x {tokens_per_step:,} tokens = {common.fmt_count(total_steps * tokens_per_step)}")

    variants = [Variant(n, H.VARIANTS[n], d, args, total_steps, device) for n in args.variants]
    for v in variants:
        log(f"variant {v.name:<16} {v.n_params / 1e6:6.1f}M trainable params  {v.spec['about']}")
    if extra_ids:
        log(f"multi-layer variants read decoder layers {extra_ids} + the final layer")

    step, tokens, train_time = 0, 0, 0.0
    if args.resume and os.path.exists(ckpt_path(args)):
        ck = torch.load(ckpt_path(args), map_location=device, weights_only=False)
        if sorted(ck["variants"]) != sorted(args.variants):
            raise SystemExit(f"checkpoint has variants {sorted(ck['variants'])}, not {sorted(args.variants)}")
        for v in variants:
            s = ck["variants"][v.name]
            v.module.load_state_dict(s["model"])
            v.opt.load_state_dict(s["opt"])
            v.sched.load_state_dict(s["sched"])
            v.best = s["best"]
        step, tokens, train_time = ck["step"], ck["tokens"], ck["train_time"]
        torch.set_rng_state(ck["rng"].cpu())
        log(f"resumed from step {step} ({common.fmt_count(tokens)} tokens)")
    elif args.resume:
        log("no checkpoint found; starting from scratch")
    common.save_json(os.path.join(args.out, "config.json"), {
        "args": vars(args), "hardware": hw, "base_model": base_meta, "extra_layers": extra_ids,
        "head_vocab_size": vocab.size, "data": common.load_json(os.path.join(args.data_dir, "meta.json")),
        "variants": {n: H.VARIANTS[n] for n in args.variants}})

    eval_sets = build_eval_sets(args, tok.pad_token_id)
    log("eval sets: " + ", ".join(f"{k} ({sum(b[0].shape[0] for b in v)} seqs)" for k, v in eval_sets.items()))

    def run_eval(tag):
        t0 = time.time()
        for v in variants:
            v.module.eval()
        res = evaluate(args, base, vocab, variants, eval_sets, extra_ids, device, amp)
        for v in variants:
            v.module.train()
        write_eval(args, res, step, tokens, log)
        for v in variants:
            sc = score_of(res[v.name])
            export_heads(args, v, sub_ids, base_meta, extra_ids, "last", step, tokens, res[v.name])
            if sc > v.best and step > 0:
                v.best = sc
                export_heads(args, v, sub_ids, base_meta, extra_ids, "best", step, tokens, res[v.name])
        log(f"(eval took {time.time() - t0:.0f}s)")
        return res

    if step == 0 and not args.skip_eval0:
        res0 = run_eval("step0")
        tps0 = {round(score_of(r), 6) for r in res0.values()}
        log("step-0 check: all variants start identical (zero-init heads) = " + str(len(tps0) == 1))

    stop = {"reason": None, "count": 0}

    def on_signal(sig, _frame):
        stop["count"] += 1
        stop["reason"] = "interrupted"
        if stop["count"] > 1:
            raise KeyboardInterrupt
        print("\nstop requested: finishing this step, saving, then exiting (Ctrl+C again to abort)", flush=True)

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    session_start = time.time()
    window_t, window_tok, step_times = time.time(), 0, []
    for v in variants:
        v.module.train()
    while step < total_steps and stop["reason"] is None:
        common.sync(device)
        t_step = time.time()
        for micro in range(args.grad_accum):
            ids = train.batch((step * args.grad_accum + micro) * args.micro_bs, args.micro_bs)
            ids = ids.to(device, non_blocking=True)
            train_micro(args, base, vocab, variants, ids, extra_ids, device, amp)
        gnorms = {}
        for v in variants:
            gnorms[v.name] = float(torch.nn.utils.clip_grad_norm_(v.module.parameters(), args.grad_clip))
            v.opt.step()
            v.opt.zero_grad(set_to_none=True)
            v.sched.step()
        common.sync(device)
        dt = time.time() - t_step
        step += 1
        tokens += tokens_per_step
        train_time += dt
        step_times.append(dt)
        window_tok += tokens_per_step

        if step % args.log_every == 0 or step == total_steps:
            el = time.time() - window_t
            tps = window_tok / el
            eta_h = (total_steps - step) * tokens_per_step / max(tps, 1e-9) / 3600
            parts = []
            for v in variants:
                agree = (v.agree / v.count.clamp(min=1)).tolist()
                parts.append(f"{v.name} {float(v.loss_sum) / max(v.micro, 1):.3f} "
                             f"({'/'.join(f'{a:.2f}'[1:] if a < 1 else '1.0' for a in agree)})")
            log(f"step {step}/{total_steps} | {common.fmt_count(tokens)} tok | {tps:,.0f} tok/s | ETA {eta_h:.1f}h | "
                f"lr {variants[0].sched.get_last_lr()[0]:.2e} | " + " | ".join(parts))
            with open(os.path.join(args.out, "train_log.csv"), "a", newline="") as fh:
                w = csv.writer(fh)
                if fh.tell() == 0:
                    w.writerow(["step", "tokens", "tok_per_s", "lr", "variant", "loss", "grad_norm"]
                               + [f"train_agree_{k}" for k in range(1, args.num_heads + 1)])
                for v in variants:
                    w.writerow([step, tokens, f"{tps:.1f}", f"{v.sched.get_last_lr()[0]:.3e}", v.name,
                                f"{float(v.loss_sum) / max(v.micro, 1):.5f}", f"{gnorms[v.name]:.4f}"]
                               + [f"{a:.4f}" for a in (v.agree / v.count.clamp(min=1)).tolist()])
            for v in variants:
                v.reset_stats(args.num_heads, device)
            window_t, window_tok = time.time(), 0

        if args.time_budget_hours and time.time() - session_start >= args.time_budget_hours * 3600:
            stop["reason"] = "time budget"
        if args.stop_at_step and step >= args.stop_at_step and step < total_steps:
            stop["reason"] = f"--stop_at_step {args.stop_at_step}"
        if step % args.eval_every == 0 and step < total_steps:
            run_eval(f"step{step}")
        if step % args.save_every == 0 or stop["reason"] is not None:
            save_ckpt(args, variants, step, tokens, train_time, stop["reason"])

    reason = stop["reason"] or "finished"
    log(f"training stopped at step {step}: {reason}")
    final = run_eval("final")
    for v in variants:
        export_heads(args, v, sub_ids, base_meta, extra_ids, "final", step, tokens, final[v.name])
    save_ckpt(args, variants, step, tokens, train_time, reason)

    unchanged = common.weight_fingerprint(base) == fingerprint
    log(f"base model weights unchanged: {unchanged}")
    steady = step_times[3:] or step_times
    tok_s = tokens_per_step / (sum(steady) / max(len(steady), 1)) if steady else float("nan")
    log(f"training throughput: {tok_s:,.0f} tokens/s for {len(variants)} variants | "
        f"train time {train_time / 3600:.2f}h | peak GPU memory {common.peak_mem_gib(device):.2f} GiB")
    common.save_json(os.path.join(args.out, "training_cost.json"), {
        "variants": [v.name for v in variants], "steps": step, "tokens": tokens,
        "train_hours": train_time / 3600, "tokens_per_s": tok_s, "peak_mem_gib": common.peak_mem_gib(device),
        "hardware": hw, "stopped": reason, "base_unchanged": unchanged})
    if args.smoke:
        target = common.parse_count(args.max_tokens)
        hours = target / tok_s / 3600
        log(f"\nsmoke test OK. Projected time for {common.fmt_count(target)} tokens with these settings: "
            f"{hours:.1f} h (+ a few minutes per evaluation)")
        if device.type == "cuda":
            free = torch.cuda.get_device_properties(device).total_memory / 2**30 - common.peak_mem_gib(device)
            log(f"memory headroom: {free:.1f} GiB" + ("  -> you can try --micro_bs 8 --grad_accum 2" if free > 4 else ""))
    log(f"heads saved under {args.out}/<variant>/{{final,best,last}}.pt")


if __name__ == "__main__":
    main()
