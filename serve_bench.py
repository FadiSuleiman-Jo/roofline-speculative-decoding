#!/usr/bin/env python3
"""Step 5: multi-process load test of the speculative decoder as a server (continuous batching, length-bucketed
prefill, draft length re-chosen every step).

Processes
  server   this process: owns the GPU and runs the engine loop (serve_engine.py). Between engine steps it drains
           the shared request queue (non-blocking) and sends finished requests back to their client
  clients  --clients separate processes (serve_client.py, standard library only) simulate the users: closed-loop,
           each user sends a request, waits for the answer, sends the next. Users are spread over the processes,
           so building requests and handling answers never competes with the server for its CPU (step 3: at small
           batch the GPU waits for the CPU to launch work)

Experiments
  sweep    for each prompt regime (short: WikiText + GSM8K prompts; long: MMLU-Pro + SuperGPQA prompts) and each
           concurrency C (number of users), the same requests are served by
             continuous batching x {plain (k=0), fixed k=3, lookup by batch size, adaptive controller}
             static batching    x {plain, adaptive}   (wait for a batch, run it to completion: steps 2-4)
           repeated --repeats times in mirrored order (A..Z, Z..A), so slow drift cannot favour one configuration
  ramp     users join and leave over --ramp_seconds (2 -> 12 -> 48 -> 12 -> 2): the active batch size changes all
           the time, and the log shows the draft length each policy chose at every step

Every request generates its clean answer length (8..128 tokens, greedy, no early stop), so all configurations
produce the same amount of output from the same prompts.

Reported per run: throughput (output tokens/s), latency p50/p90/p99 (client send -> client receive), time to first
token, time per output token, queueing time, mean active rows and draft length, tokens per row-step, draft hit
rate, work efficiency (output tokens / token positions computed), attention efficiency (cache columns each row
needs / columns read), prefill padding, GPU busy share, controller cost, KV rows moved by compaction, Little's law.

    python serve_bench.py                     # ~50 min -> results/serving/
    python serve_bench.py --concurrency 1 16 --repeats 1 --no_ramp     # quick look

Writes results/serving/: runs.csv, requests.csv, steps.csv.gz, ramp_steps.csv, ramp_requests.csv, serving.log,
serving_meta.json
"""
import argparse
import csv
import gzip
import json
import multiprocessing as mp
import os
import queue
import random
import time
import traceback

import numpy as np
import torch

import bench_baseline as bb
import controller as C
import hpc_bench as HB
import serve_client
import serve_engine as SE
import spec_decode as SD

REGIMES = "short=wikitext,gsm8k;long=mmlu_pro,supergpqa"
POLICIES = ["fixed_0", "fixed_3", "lookup_batch", "adaptive"]
STATIC_POLICIES = ["fixed_0", "adaptive"]


def gpu_state(device):
    try:
        return int(torch.cuda.temperature(device)), int(torch.cuda.clock_rate(device))
    except Exception:
        return "", ""


def pct(xs, q):
    return float(np.percentile(np.asarray(xs, dtype=float), q)) if len(xs) else float("nan")


def parse_regimes(spec, groups):
    out = {}
    for part in spec.split(";"):
        name, gs = part.split("=")
        gs = [g for g in gs.split(",") if g in groups]
        if gs:
            out[name.strip()] = gs
    return out


def request_pool(sets, groups, live, max_new):
    """(group, prompt, n_new) for the first `live` prompts of each group: prompts the controller was not tuned on."""
    pool = {}
    for g in groups:
        prompts, lens = HB.group_prompts(sets[g], max_new)
        n = min(live, len(prompts))
        pool[g] = [(g, prompts[i], lens[i]) for i in range(n)]
    return pool


def draw_requests(pool, n, rng, tag):
    """n requests, groups equally likely, each group's prompts in a shuffled cycle (no repeats until all used)."""
    order = {g: rng.sample(range(len(v)), len(v)) for g, v in pool.items()}
    pos = {g: 0 for g in pool}
    groups = sorted(pool)
    out = []
    for i in range(n):
        g = groups[rng.randrange(len(groups))]
        j = order[g][pos[g] % len(order[g])]
        pos[g] += 1
        grp, prompt, n_new = pool[g][j]
        out.append((f"{tag}:{i}", grp, prompt, n_new))
    return out


def split_users(users, n_clients):
    per = [[] for _ in range(n_clients)]
    for i, u in enumerate(users):
        per[i % n_clients].append(u)
    return per


class Server:
    """The GPU process's side of the queues: start the clients, run one experiment at a time."""

    def __init__(self, n_clients, log):
        self.ctx = mp.get_context("spawn")  # never fork a process that holds a CUDA context
        self.req_q, self.res_q = self.ctx.Queue(), self.ctx.Queue()
        self.resp_qs = [self.ctx.Queue() for _ in range(n_clients)]
        self.ctl_qs = [self.ctx.Queue() for _ in range(n_clients)]
        self.procs = [self.ctx.Process(target=serve_client.client_main,
                                       args=(c, self.req_q, self.resp_qs[c], self.ctl_qs[c], self.res_q), daemon=True)
                      for c in range(n_clients)]
        t = time.perf_counter()
        for p in self.procs:
            p.start()
        self.n, self.log = n_clients, log
        for _ in range(n_clients):  # every client is up (spawned and imported) before the first run starts
            msg = self.res_q.get(timeout=300)
            assert msg[0] == "ready", msg
        self.start_s = time.perf_counter() - t

    def run(self, engine, run_id, users, timeout_s, device):
        """Serve one experiment. Returns (records, status, wall seconds, t0, idle seconds)."""
        per = split_users(users, self.n)
        for q in self.resp_qs + [self.req_q, self.res_q]:  # nothing from an earlier run may leak into this one
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
        t0 = time.monotonic() + 0.5
        for c in range(self.n):
            self.ctl_qs[c].put(("run", run_id, t0, per[c]))
        results, status, idle = [], "ok", 0.0
        got = 0

        def add(msg):
            rid_run, rid, cid, user, group, prompt, n_new, t_send = msg
            if rid_run != run_id:
                return  # sent during an earlier, aborted run
            engine.add(SE.Request(rid=rid, prompt=prompt, n_new=n_new, run_id=run_id, client=cid, user=user,
                                  group=group, t_send=t_send), t=time.monotonic())

        def abort():
            engine.waiting.clear()
            if hasattr(engine, "active"):
                engine.active.clear()
            for q in self.resp_qs:
                q.put(("abort", run_id))

        while got < self.n:
            while True:  # every request that has arrived joins the engine's queue
                try:
                    add(self.req_q.get_nowait())
                except queue.Empty:
                    break
            if engine.has_work():
                try:
                    for r in engine.step():
                        self.resp_qs[r.client].put(("resp", r.run_id, r.rid, r.result()))
                except torch.cuda.OutOfMemoryError:
                    status = "OOM"
                    abort()
                    bb.free_memory(device)
            else:
                t = time.perf_counter()
                try:
                    add(self.req_q.get(timeout=0.005))
                except queue.Empty:
                    pass
                if time.monotonic() > t0:
                    idle += time.perf_counter() - t
            try:
                cid, rid_run, recs = self.res_q.get_nowait()
                results += recs
                got += 1
            except queue.Empty:
                pass
            if status == "ok" and time.monotonic() - t0 > timeout_s:
                status = "timeout"
                self.log(f"    run {run_id}: over {timeout_s:.0f} s, aborted")
                abort()
        # requests still queued after an abort (a client may have sent one more): drop them
        while True:
            try:
                self.req_q.get_nowait()
            except queue.Empty:
                break
        return results, status, time.monotonic() - t0, t0, idle

    def close(self):
        for q in self.ctl_qs:
            q.put(("stop",))
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()


def summarize(recs, engine, wall, t0, idle, C_users):
    """One row of runs.csv from the requests' records and the engine's counters."""
    st = engine.stats
    lat = [r["t_recv"] - r["t_send"] for r in recs]
    ttft = [r["t_first"] - r["t_send"] for r in recs]
    queue_s = [r["t_admit"] - r["t_arrive"] for r in recs]
    pickup = [r["t_arrive"] - r["t_send"] for r in recs]  # IPC + waiting for the step the server is running
    tpot = [(r["t_done"] - r["t_first"]) / (r["n_new"] - 1) for r in recs if r["n_new"] > 1]
    tokens = sum(r["n_new"] for r in recs)
    start = min((r["t_send"] for r in recs), default=t0)
    end = max((r["t_recv"] for r in recs), default=t0)
    span = max(end - start, 1e-9)
    steps = [s for s in engine.step_log if s["kind"] in ("decode", "batch")]
    dur = sum(s["ms"] for s in steps) or 1e-9
    mean_n = sum(s["n"] * s["ms"] for s in steps) / dur
    mean_k = sum(float(s["k"] or 0) * s["ms"] for s in steps) / dur
    in_sys = sum((s["n"] + s["waiting"]) * s["ms"] for s in steps) / dur
    busy_ms = st["prefill_ms"] + st["decode_ms"] + st["retire_ms"]
    useful = sum(r["n_new"] - 1 for r in recs)
    lam = len(recs) / span
    out = dict(requests=len(recs), tokens=tokens, wall_s=round(span, 3), tok_s=round(tokens / span, 2),
               req_s=round(lam, 3),
               lat_p50=round(pct(lat, 50), 4), lat_p90=round(pct(lat, 90), 4), lat_p99=round(pct(lat, 99), 4),
               lat_mean=round(float(np.mean(lat)) if lat else float("nan"), 4),
               ttft_p50=round(pct(ttft, 50), 4), ttft_p99=round(pct(ttft, 99), 4),
               tpot_p50_ms=round(1000 * pct(tpot, 50), 3), queue_mean=round(float(np.mean(queue_s)) if queue_s else 0, 4),
               queue_p99=round(pct(queue_s, 99), 4), pickup_p50_ms=round(1e3 * pct(pickup, 50), 3),
               mean_active=round(mean_n, 2), mean_k=round(mean_k, 3), steps=st["steps"],
               tok_per_row_step=round(st["emitted"] / st["row_steps"], 4) if st["row_steps"] else "",
               hit_rate=round(st["accepted"] / st["drafted"], 4) if st["drafted"] else "",
               work_eff=round(useful / st["positions"], 4) if st["positions"] else "",
               attn_eff=round(st["attn_used"] / st["attn_computed"], 4) if st["attn_computed"] else "",
               prefill_eff=round(st["prefill_tokens"] / st["prefill_positions"], 4) if st["prefill_positions"] else "",
               prefill_passes=st["prefill_passes"],
               prefill_share=round(st["prefill_ms"] / busy_ms, 4) if busy_ms else "",
               gpu_busy=round(busy_ms / 1000 / span, 4),
               controller_us=round(1000 * st["controller_ms"] / st["steps"], 2) if st["steps"] else "",
               syncs_per_step=round(st["syncs"] / st["steps"], 3) if st["steps"] and "syncs" in st else "",
               probes=getattr(getattr(engine, "policy", None), "probes", ""),
               moved_rows=st["moved_rows"], moved_gib=round(st["moved_bytes"] / 2**30, 3),
               retire_ms_per_step=round(st["retire_ms"] / st["steps"], 3) if st["steps"] else "",
               in_system=round(in_sys, 2), littles_law=round(lam * float(np.mean(lat)) / C_users, 3) if lat else "",
               idle_s=round(idle, 3))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", default=bb.DEFAULT_MODEL_DIR)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--heads", default="runs/night1/teacher_kl_ml/final.pt")
    ap.add_argument("--config", default="results/controller/controller_config.json")
    ap.add_argument("--cost", nargs="+", default=["results/hpc/cost_table.csv"],
                    help="cost table(s); several, one per --context of hpc_bench.py, give adaptive_ctx its T(B, k, L)")
    ap.add_argument("--out", default="results/serving")
    ap.add_argument("--regimes", default=REGIMES, help="name=group,group;name=...")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--policies", nargs="+", default=POLICIES, help="continuous batching")
    ap.add_argument("--static_policies", nargs="*", default=STATIC_POLICIES, help="static batching (no value = none)")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--clients", type=int, default=4, help="client processes")
    ap.add_argument("--per_user", type=int, default=3, help="requests per user")
    ap.add_argument("--min_requests", type=int, default=12)
    ap.add_argument("--live", type=int, default=64, help="prompts 0..live-1 of each group (not used for tuning)")
    ap.add_argument("--max_new", type=int, default=128)
    ap.add_argument("--max_slots", type=int, default=64)
    ap.add_argument("--prefill", default="bucket", choices=["bucket", "single", "fifo"])
    ap.add_argument("--prefill_tokens", type=int, default=4096, help="largest padded prefill pass (rows x length)")
    ap.add_argument("--static_wait_ms", type=float, default=20.0)
    ap.add_argument("--elide_sync", default="on", choices=["on", "off"],
                    help="on: plain steps skip the GPU->CPU synchronisation (step 5b); off: step 5 behaviour")
    ap.add_argument("--probe_off", type=int, default=16,
                    help="adaptive, continuous batching: one step with one head every N steps while the heads are off "
                         "(step 5b; 0 = never, step 5 behaviour)")
    ap.add_argument("--no_ramp", action="store_true")
    ap.add_argument("--ramp_regime", default="short")
    ap.add_argument("--ramp_policies", nargs="+", default=["fixed_0", "fixed_3", "adaptive"])
    ap.add_argument("--ramp_seconds", type=float, default=100.0)
    ap.add_argument("--ramp_users", type=int, nargs=3, default=[2, 10, 36], help="base, +middle, +peak users")
    ap.add_argument("--run_timeout", type=float, default=600.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mem_cap_gib", type=float, default=None)
    ap.add_argument("--mem_reserve_gib", type=float, default=0.5)
    ap.add_argument("--act_reserve_gib", type=float, default=2.0, help="GPU memory kept for activations")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    try:
        _main(args)
    except SystemExit:
        raise
    except BaseException as e:
        with open(os.path.join(args.out, "serving.log"), "a") as fh:
            what = ("OUT OF GPU MEMORY" if isinstance(e, torch.cuda.OutOfMemoryError) else
                    "INTERRUPTED (Ctrl+C)" if isinstance(e, KeyboardInterrupt) else "ERROR")
            fh.write(f"\n{what} ({type(e).__name__}):\n" + traceback.format_exc())
        raise


def _main(args):
    log_path = os.path.join(args.out, "serving.log")
    if os.path.exists(log_path):
        os.remove(log_path)
    log = bb.Logger(log_path)
    device = bb.pick_device()
    clock = bb.Clock(device)
    hw = bb.hardware_info(device)
    hw["memory"] = bb.cap_gpu_memory(device, args.mem_cap_gib, args.mem_reserve_gib)
    with open(args.config) as fh:
        config = json.load(fh)
    cost = C.CostModel.from_csvs(args.cost, diverged=config.get("plain_after_divergence_ms") or None)
    if "adaptive_ctx" in args.policies + args.static_policies + args.ramp_policies and not cost.has_context():
        raise SystemExit("adaptive_ctx needs cost tables at two or more contexts: --cost a.csv b.csv ...")
    sets = torch.load(os.path.join(args.data_dir, "eval_sets.pt"), weights_only=False)["sets"]
    regimes = parse_regimes(args.regimes, sets)
    log(f"===== {bb.now()}  serve_bench.py  heads={args.heads}\nhardware: {hw}")
    model, tok = bb.load_base(args.model_dir, torch.bfloat16, device)
    dec = SD.load_decoder(model, args.heads)
    kmax = max([C.make(p, cost, config).max_k for p in args.policies + args.static_policies + args.ramp_policies]
               + [0])
    kv_tok = bb.kv_bytes_per_token(model)
    server = Server(args.clients, log)
    log(f"{args.clients} client processes started in {server.start_s:.1f} s; regimes {regimes}; concurrency "
        f"{args.concurrency}; continuous {args.policies}; static {args.static_policies}; {args.repeats} repeats; "
        f"prefill {args.prefill} (<= {args.prefill_tokens} tokens per pass); plain steps without GPU sync: "
        f"{args.elide_sync}; adaptive probes one head every {args.probe_off} steps while the heads are off")
    meta = {"created": bb.now(), "hardware": hw, "base_model": bb.model_meta(args.model_dir), "args": vars(args),
            "config": config, "kv_bytes_per_token": kv_tok, "regimes": {},
            "engine": {"elide_sync": args.elide_sync == "on", "probe_off": args.probe_off,
                       "version": ("step 7" if "adaptive_ctx" in args.policies else "step 5b")
                       if (args.elide_sync == "on" or args.probe_off) else "step 5",
                       "cost_tables": list(args.cost)}}
    run_rows, req_rows, step_rows = [], [], []
    run_no = 0

    def one(regime, Cu, sched, pol, rep, users, slots, max_len, store_steps=True, kind="sweep"):
        nonlocal run_no
        run_no += 1
        run_id = f"{kind}{run_no}"
        bb.free_memory(device)
        if sched == "continuous":
            eng = SE.Engine(dec, slots, max_len, serving_policy(pol, cost, config, args), prefill=args.prefill,
                            prefill_tokens=args.prefill_tokens, elide_sync=args.elide_sync == "on")
        else:
            eng = SE.StaticServer(dec, lambda: C.make(pol, cost, config), max_batch=slots,
                                  wait_ms=args.static_wait_ms, clock=clock)
        g0 = gpu_state(device)
        recs, status, wall, t0, idle = server.run(eng, run_id, users, args.run_timeout, device)
        g1 = gpu_state(device)
        peak = bb.peak_reserved_gib(device)
        row = dict(run_id=run_id, kind=kind, regime=regime, users=Cu, sched=sched, policy=pol, rep=rep, slots=slots,
                   max_len=max_len, status=status, **summarize(recs, eng, wall, t0, idle, Cu),
                   peak_gib=round(peak, 2) if peak == peak else "",
                   gpu_temp_c=f"{g0[0]}-{g1[0]}" if g0[0] != "" else "", sm_clock_mhz=f"{g0[1]}-{g1[1]}" if g0[1] != "" else "")
        for r in recs:
            r.update(run_id=run_id, regime=regime, users=Cu, sched=sched, policy=pol, rep=rep)
            for key in ("t_send", "t_arrive", "t_admit", "t_first", "t_done", "t_recv"):
                r[key] = round(r[key] - t0, 6)
        if store_steps:
            for s in eng.step_log:
                s = dict(s, t=round(s["t"] - t0, 6), run_id=run_id)
                step_rows.append(s)
        steps_log = [dict(s, t=round(s["t"] - t0, 6)) for s in eng.step_log]
        eng.close()
        del eng
        bb.free_memory(device)
        log(f"  {regime:<6} C={Cu:<3} {sched:<10} {pol:<13} rep {rep}: {row['tok_s']:8.1f} tok/s  latency p50 "
            f"{row['lat_p50']:6.2f} s p99 {row['lat_p99']:6.2f} s  TTFT p50 {row['ttft_p50']:6.3f} s  active "
            f"{row['mean_active']:5.1f}  k {row['mean_k']:.2f}  work eff {row['work_eff']}  attn eff {row['attn_eff']}  "
            f"GPU busy {row['gpu_busy']:.0%}  {status}")
        return row, recs, steps_log

    try:
        for regime, groups in regimes.items():
            pool = request_pool(sets, groups, args.live, args.max_new)
            all_reqs = [x for v in pool.values() for x in v]
            max_len = max(len(p) for _, p, _ in all_reqs) + args.max_new + 2 * (kmax + 1)
            if device.type == "cuda":
                cap = (hw["memory"].get("cap_gib") or hw["memory"].get("total_gib")) * 2**30
                budget = cap - torch.cuda.memory_reserved(device) - args.act_reserve_gib * 2**30
                slots = int(min(args.max_slots, budget // (max_len * kv_tok)))
            else:
                slots = args.max_slots
            if slots < 1:
                log(f"  {regime}: a pool row of {max_len} tokens does not fit in GPU memory, skipped")
                continue
            plen = [len(p) for _, p, _ in all_reqs]
            meta["regimes"][regime] = dict(groups=groups, prompts=len(all_reqs), max_len=max_len, slots=slots,
                                           pool_gib=round(slots * max_len * kv_tok / 2**30, 2),
                                           prompt_len_mean=round(float(np.mean(plen)), 1), prompt_len_max=max(plen),
                                           answer_len_mean=round(float(np.mean([n for _, _, n in all_reqs])), 1))
            log(f"\n{regime}: groups {groups}, {len(all_reqs)} prompts (mean {np.mean(plen):.0f}, max {max(plen)} tokens), "
                f"pool {slots} rows x {max_len} columns = {slots * max_len * kv_tok / 2**30:.2f} GiB")
            warm_up(dec, cost, config, all_reqs, slots, max_len, args, device)
            configs = [("continuous", p) for p in args.policies] + [("static", p) for p in args.static_policies]
            for Cu in args.concurrency:
                n_req = max(args.min_requests, args.per_user * Cu)
                rng = random.Random(f"{args.seed}:{regime}:{Cu}")
                reqs = draw_requests(pool, n_req, rng, f"{regime}{Cu}")
                users = [dict(user=u, start=0.0, stop=float("inf"), cycle=False, reqs=reqs[u::Cu]) for u in range(Cu)]
                for rep in range(args.repeats):
                    for sched, pol in (configs if rep % 2 == 0 else configs[::-1]):
                        row, recs, _ = one(regime, Cu, sched, pol, rep, users, slots, max_len)
                        run_rows.append(row)
                        req_rows += recs
                HB.write_csv(os.path.join(args.out, "runs.csv"), run_rows)  # after every concurrency: partial results
        HB.write_csv(os.path.join(args.out, "requests.csv"), req_rows)
        with gzip.open(os.path.join(args.out, "steps.csv.gz"), "wt", newline="") as fh:
            if step_rows:
                fields = []
                for s in step_rows:
                    fields += [k for k in s if k not in fields]
                w = csv.DictWriter(fh, fieldnames=fields)
                w.writeheader()
                w.writerows(step_rows)
        summary_tables(run_rows, log)

        if not args.no_ramp and args.ramp_regime in meta["regimes"]:
            ramp(args, sets, regimes, meta, one, log)
    finally:
        server.close()
    meta["client_start_s"] = round(server.start_s, 2)
    bb.save_json(os.path.join(args.out, "serving_meta.json"), meta)
    log(f"\nwrote {args.out}/: runs.csv, requests.csv, steps.csv.gz, ramp_*.csv, serving_meta.json "
        f"(then: python plot_hpc.py)")


def serving_policy(name, cost, config, args):
    """A controller for continuous batching: as in step 4, plus probing while the heads are off (--probe_off)."""
    ctrl = C.make(name, cost, config)
    if isinstance(ctrl, C.Adaptive):
        ctrl.probe_off = args.probe_off
    return ctrl


def warm_up(dec, cost, config, reqs, slots, max_len, args, device):
    """Run every policy once on a few requests in this process (no clients): first-use costs (CUDA kernel selection,
    memory pool growth) fall here, not into the first measured run."""
    pols = list(dict.fromkeys(args.policies + args.static_policies + args.ramp_policies))
    few = sorted(reqs, key=lambda x: len(x[1]))[-min(len(reqs), max(2, min(slots, 4))):]
    for pol in pols:
        eng = SE.Engine(dec, slots, max_len, serving_policy(pol, cost, config, args), prefill=args.prefill,
                        prefill_tokens=args.prefill_tokens, log_steps=False, elide_sync=args.elide_sync == "on")
        for i, (g, p, n) in enumerate(few):
            eng.add(SE.Request(rid=i, prompt=p, n_new=min(n, 16)))
        while eng.has_work():
            eng.step()
        eng.close()
        del eng
    bb.free_memory(device)


def ramp(args, sets, regimes, meta, one, log):
    """Users join and leave: base users for the whole run, `mid` more from 20% to 80% of it, `peak` more from 40% to
    60%. Each user goes round its own random request list until its window closes."""
    regime = args.ramp_regime
    pool = request_pool(sets, regimes[regime], args.live, args.max_new)
    info = meta["regimes"][regime]
    T = args.ramp_seconds
    base, mid, peak = args.ramp_users
    windows = [(0.0, T)] * base + [(0.2 * T, 0.8 * T)] * mid + [(0.4 * T, 0.6 * T)] * peak
    rng = random.Random(f"{args.seed}:ramp")
    users = [dict(user=u, start=a, stop=b, cycle=True, reqs=draw_requests(pool, 64, rng, f"ramp{u}"))
             for u, (a, b) in enumerate(windows)]
    log(f"\nramp ({regime}): {base} users for {T:.0f} s, +{mid} from {0.2 * T:.0f} to {0.8 * T:.0f} s, +{peak} from "
        f"{0.4 * T:.0f} to {0.6 * T:.0f} s (peak {base + mid + peak} users, pool {info['slots']} rows)")
    rows, reqs, steps = [], [], []
    for pol in args.ramp_policies:
        row, recs, st = one(regime, len(windows), "continuous", pol, 0, users, info["slots"], info["max_len"],
                            store_steps=False, kind="ramp")
        rows.append(row)
        reqs += recs
        steps += [dict(s, policy=pol) for s in st]
        dec_steps = [s for s in st if s["kind"] == "decode"]
        for a, b in ((0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)):
            ph = [s for s in dec_steps if a * T <= s["t"] < b * T]
            lat = [r["t_recv"] - r["t_send"] for r in recs if a * T <= r["t_send"] < b * T]
            if ph:
                log(f"      {a * T:5.0f}-{b * T:5.0f} s: active {np.mean([s['n'] for s in ph]):5.1f}  k "
                    f"{np.mean([s['k'] for s in ph]):.2f} (min {min(s['k'] for s in ph)}, max {max(s['k'] for s in ph)})"
                    f"  latency p50 {pct(lat, 50):.2f} s  ({len(lat)} requests sent)")
    HB.write_csv(os.path.join(args.out, "ramp_runs.csv"), rows)
    HB.write_csv(os.path.join(args.out, "ramp_requests.csv"), reqs)
    HB.write_csv(os.path.join(args.out, "ramp_steps.csv"), steps)


def summary_tables(rows, log):
    ok = [r for r in rows if r["status"] == "ok"]
    if not ok:
        return
    log("\nmean over repeats; throughput relative to continuous batching with plain decoding (k=0) at the same "
        "users; latency p99 in seconds")
    cfgs = []
    for r in ok:
        c = (r["sched"], r["policy"])
        if c not in cfgs:
            cfgs.append(c)
    short = {"fixed_0": "k0", "fixed_3": "k3", "lookup_batch": "lookup", "adaptive": "adaptive",
             "accept_only": "accept"}
    head = "".join(f"{(s[:4] + ' ' + short.get(p, p)):>17}" for s, p in cfgs)
    for regime in dict.fromkeys(r["regime"] for r in ok):
        log(f"  {regime:<6} {'users':>5}" + head)
        for Cu in sorted({r["users"] for r in ok if r["regime"] == regime}):
            def m(s, p, key):
                v = [r[key] for r in ok if r["regime"] == regime and r["users"] == Cu and r["sched"] == s
                     and r["policy"] == p]
                return float(np.mean(v)) if v else float("nan")
            base = m("continuous", "fixed_0", "tok_s")
            cells = "".join(f"{m(s, p, 'tok_s') / base:>9.2f}x {m(s, p, 'lat_p99'):5.1f}s" for s, p in cfgs)
            log(f"  {'':<6} {Cu:>5}" + cells)


if __name__ == "__main__":
    main()
