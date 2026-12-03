# MTP head training on a frozen Qwen3-1.7B-Base

Trains several variants of Medusa-style draft heads on one frozen base model, each with a
different teaching method, so you get heads with different acceptance levels for the
controller to choose between later.

All variants are trained in the same run: every batch goes through the base model once
(no gradients) and the same hidden states feed every variant. Four variants therefore cost
much less than four separate runs, and no hidden-state cache has to be written to disk.

| variant | teaching method |
|---|---|
| `raw_ce` | cross-entropy on the real text token at t+1+k (Medusa-1) |
| `self_ce` | cross-entropy on the base model's own greedy token (hard self-distillation) |
| `teacher_kl` | KL to the base model's full next-token distribution (soft distillation, as in Hydra++) |
| `teacher_kl_ml` | `teacher_kl` with input fused from layers at 1/3 and 2/3 depth plus the last layer (EAGLE-3 style) |
| `teacher_kl_deep` | optional: `teacher_kl` with 2 residual blocks per head |

The heads only read the base model's hidden states; they never write into it. The base model is
frozen (checked at load time), and the weight fingerprint is compared before and after training.

## Files

| file | step |
|---|---|
| `selftest.py` | runs everything on a tiny fake Qwen3 model (no downloads, ~2 min); 54 checks |
| `download_model.py` | 1. download Qwen3-1.7B-Base pinned to an exact commit, check it loads frozen |
| `prepare_data.py` | 2. tokenise FineWeb-Edu + WikiText-103 train + GSM8K train (+1M held-out tokens) |
| `make_eval_sets.py` | 3. WikiText, GSM8K, MMLU-Pro and SuperGPQA prompts, answered greedily by the base model and cut where each answer really ends |
| `build_head_vocab.py` | 4. pick the heads' output vocabulary from coverage measurements |
| `bench_baseline.py` | plain decoding baseline (TTFT, step latency, tokens/s, memory) and the cost of verifying k drafted tokens |
| `train_heads.py` | 5. train all variants together, evaluating as it goes |
| `summarize.py` | 6. comparison table per prompt group |
| `eval_heads.py` | re-score saved heads on the current eval sets (no training), test variant mixing, save acceptance traces |
| `fast_attention.py` | `sdpa_fold`: the same attention as Hugging Face's `sdpa`, without copying the KV cache when a mask is needed |
| `profile_attention.py` | where the time of a verification pass goes (PyTorch profiler, Chrome traces) and `sdpa` vs `sdpa_fold` |
| `spec_decode.py` | the speculative decoder: batched, per-row acceptance, greedy and lossless sampling; k=0 is plain decoding |
| `test_decoder.py` | step 2: correctness tests (float32 exactness, sampling statistics) and a first speed look |
| `hpc_bench.py` | step 3: GPU peaks, per-pass cost and roofline data, ablation of the system fixes, end-to-end sweep, Amdahl breakdown, replay-simulator check |
| `plot_hpc.py` | the paper's figures (PDF/PNG) and LaTeX tables from `results/hpc/` and `results/controller/`, one command |
| `controller.py` | step 4: draft-length controllers (fixed k, lookup tables, acceptance-only rule, our adaptive controller) and the measured cost model T(B, k); step 7: T(B, k, L) from tables at several contexts, `adaptive_ctx` |
| `sim_controller.py` | step 4: replay simulator; tunes the adaptive controller and builds the lookup tables on prompts the benchmark does not use |
| `bench_controller.py` | step 4: every draft-length method live on the same prompts, bootstrap confidence intervals, % of the oracle |
| `serve_engine.py` | step 5: continuous batching engine (pool KV cache, length-bucketed prefill, per-step draft length, compaction) and the static-batching baseline |
| `serve_client.py` | step 5: load-generating client process (standard library only): closed-loop users |
| `serve_bench.py` | step 5: multi-process load test: server (GPU) + client processes, prompt regimes x concurrency x policies, load ramp |
| `compare_serving.py` | step 5b: two serving runs before/after the fixes, noise floor from the unchanged static configurations |
| `compare_ctx.py` | step 7: the cost of a pass in context (line per batch and k, leave-one-context-out check) and adaptive vs adaptive_ctx under load |
| `heads.py` | head modules, `load_heads()` and `propose()` for the decoder and controller later |
| `common.py` | base model loading, feature extraction, token files |

## Commands

```bash
# 0. unpack next to the GPT-2 project and use its virtual environment
cd ~/project7
unzip /mnt/c/Users/<your-windows-user>/Downloads/qwen_heads.zip
cd qwen_heads
source ~/project7/.venv/bin/activate
python -c "import torch, transformers, datasets; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
python selftest.py                     # expect: self-test: 54/54 checks passed

# 1. base model (3.4 GB), pinned commit recorded in models/Qwen3-1.7B-Base/BASE_MODEL.json
python download_model.py

# 2. training data: ~20M FineWeb-Edu + 3M WikiText + ~3M GSM8K tokens, 1M held out (a few minutes)
python prepare_data.py

# 3. evaluation prompt groups: 128 prompts each from WikiText (prose), GSM8K (grade-school math),
#    MMLU-Pro (10-option questions, 14 subjects) and SuperGPQA (graduate-level, 285 disciplines); the model
#    answers each with 256 tokens (~10-15 min)
python make_eval_sets.py
less data/eval_samples.txt             # what the base model actually writes

# 4. head vocabulary (~5-10 min); prints a coverage table and saves vocab/head_vocab.pt
python build_head_vocab.py

# 4b. baseline (~10 min): correctness checks in float32, then plain decoding per prompt group
#     and batch size, then the verification-cost table -> results/  (~25 min with 4 groups)
python bench_baseline.py

# 5. smoke test: ~15 steps, prints tokens/s, peak memory and projected hours
python train_heads.py --smoke

# 6. overnight run, inside tmux so closing the terminal doesn't kill it
tmux new -s heads
python train_heads.py --out runs/night1 --max_tokens 20M --time_budget_hours 9
#   detach: Ctrl+B then D      reattach: tmux attach -t heads
#   watch:  tail -f runs/night1/train.log      GPU: watch -n 5 nvidia-smi

# 7. next morning
python summarize.py runs/night1
python summarize.py runs/night1 --step 0   # the untrained starting point, for comparison
```

### If something goes wrong

- Out of memory: `--micro_bs 2 --grad_accum 8` (same tokens per step) and/or `--chunk 512`.
- Lots of memory left after the smoke test: `--micro_bs 8 --grad_accum 2` is a bit faster.
- Interrupted (Ctrl+C, crash, PC slept): `python train_heads.py --out runs/night1 --max_tokens 20M --resume`
  continues from the last checkpoint (saved every 100 steps) with the same data order.
- Ctrl+C once stops cleanly after the current step: it saves, evaluates and exports the heads.
- Add the fifth variant: `--variants raw_ce self_ce teacher_kl teacher_kl_ml teacher_kl_deep`.
- Faster downloads, no rate-limit warnings: `export HF_TOKEN=<your token>` (optional).
- Keep Windows from sleeping during the night. If it sleeps, WSL pauses and training stops.

## What the run produces

```
runs/night1/
  train.log              everything printed
  train_log.csv          loss, gradient norm, training agreement per head, tokens/s
  eval.csv               every evaluation: per variant x group x head
  config.json            all arguments, hardware, base model commit, data meta
  training_cost.json     hours, tokens/s, peak memory, "base model unchanged"
  ckpt_latest.pt         full state for --resume
  <variant>/best.pt      heads with the best mean tokens/pass on the generated groups
  <variant>/final.pt     heads at the end
  <variant>/last.pt      heads at the latest evaluation
```

Evaluation metrics, per variant and prompt group (`heldout` = FineWeb-Edu held-out text,
`gen_wikitext` / `gen_gsm8k` / `gen_mmlu_pro` / `gen_supergpqa` = the base model's own greedy answers to test prompts):

- `agree_k`: head k's greedy guess equals the base model's greedy token.
- `alpha_k`: sum over tokens of min(p, q), the chance head k's draft is accepted in sampling mode (T = 1).
- `chain_k`: heads 1..k are all right. This is the greedy acceptance of a k-token draft.
- `tps_k`: 1 + chain_1 + ... + chain_k, the greedy tokens per verification pass with draft length k.
  On the `gen_*` groups this is exactly what greedy speculative decoding would accept.

Step 0 is evaluated before any training. Every head then just repeats the base model's
next-token prediction, so all variants are identical there and later improvements are
measured against that starting point.

## Using the heads later

```python
import common, heads as H
base, tok = common.load_base("models/Qwen3-1.7B-Base")
hm, vocab, info = H.load_heads("runs/night1/teacher_kl/best.pt", base)
f = common.base_features(base, ids, info["extra_layers"])          # one verification pass
extras = [e[:, -1] for e in f["extras"]] or None
draft = H.propose(hm, vocab, f["h"][:, -1], extras, k=3)          # (B, 3) token ids for t+2..t+4
```

`info["metrics"]` holds the evaluation of that checkpoint, including the per-group `tps` curve,
which is the acceptance profile a controller needs.

## Clean answers and re-scoring saved heads

A base model does not stop after answering: it writes the next question, or loops. `make_eval_sets.py`
cuts every greedy answer at the first of: the answer marker (`#### N`, `The answer is (X).`), the next
`Question:` or section heading, a repeated 12-token stretch (loop), a 12-token stretch copied from the
prompt (WikiText only), end of text, or the token limit. Cut reasons are counted per group; report them.

```bash
python make_eval_sets.py                                   # ~20 min: 4 groups x 256 prompts, cut answers
python make_eval_sets.py --recut                           # re-apply the rules only (seconds)
python show_baseline_outputs.py --n 2                      # shows where each answer is cut and why
python eval_heads.py --run runs/night1 --out results/eval_clean   # ~10 min, no training
```

Qwen writes `).` and the blank line after it as one token, so the answer-end rule takes priority over a
`Question:` that starts after the marker; otherwise the cut would land in front of `).`.

## GPU memory in the benchmark

On Windows / WSL a full GPU does not raise an error: the driver moves the overflow into system RAM and
that configuration runs 10-100x slower. `bench_baseline.py` therefore caps PyTorch at the GPU memory that
is free at start minus 0.5 GiB (`--mem_reserve_gib`), or at `--mem_cap_gib N` (`0` = no cap). A
configuration that needs more is recorded as `OOM` in `baseline_ar.csv`, and the larger batch sizes of
that group as `skipped`. The CSV also records the padded prompt length, the padding fraction and the KV
cache the configuration needs (`kv_needed_gib`), which is what decides whether it fits.

The verification-cost table is measured `--verify_rounds 3` times. `verify_cost.csv` holds the median
round with the lowest / highest break-even, and `verify_cost_rounds.csv` holds every round.


## Attention cost of masked passes (profile_attention.py)

Qwen3-1.7B has 16 query heads sharing 8 key/value heads. Hugging Face's `sdpa` attention skips the mask
only for one new token with no padding; whenever a mask is needed (verifying k drafted tokens, or any
padded row) it copies the KV cache of every layer so each query head has its own copy (`repeat_kv`).
`fast_attention.py` adds `sdpa_fold`, which folds the two query heads of each group into the query-length
dimension and attends to the shared KV heads directly: same results, no copy.

```bash
python profile_attention.py          # ~8 min -> results/profile/ (timing.csv, breakdown.csv, top_ops.txt, traces/)
python bench_baseline.py --skip_check --attn sdpa_fold --out results_fold   # baseline with the fix
```

`profile_attention.py` first checks that `sdpa_fold` matches `sdpa` (float32: identical greedy tokens), then
times one pass over k+1 tokens for `sdpa`, `sdpa_fold` and `nomask` (no mask at all: wrong results, the
cost floor), unpadded and padded, and profiles selected configurations: GPU time split into attention,
KV copy, mask building and KV append. Traces open in https://ui.perfetto.dev.

## Speculative decoder (spec_decode.py, test_decoder.py)

One engine does plain and speculative decoding: k = 0 drafted tokens is plain autoregressive decoding, so the
baseline and the speculative decoder share all code that is not about drafting. Each pass feeds the last chosen
token plus k head drafts, verifies them in one forward pass, and accepts per row the longest prefix the base model
agrees with (greedy) or the Leviathan accept / residual-resample rule (sampling), then emits one more token from
the base model. The heads draft the next k tokens from the hidden state at the last accepted position.

The KV cache (`SlotCache`) is allocated once and zero-filled; each pass writes its k+1 entries at each row's own
position, and rejected drafts are simply masked and later overwritten, so nothing is copied. It must be zero-filled:
attention masks a position by adding -inf, and reused GPU memory can hold NaN, which survives the mask.

```bash
python test_decoder.py --heads runs/night1/teacher_kl_ml/final.pt     # ~10 min -> results/decoder/
```

Part A: float32 greedy, speculative == plain token for token for every k, per-row k, batch 8 and 1, sampling at
T = 1e-4, and oracle drafts (perfect / 30% corrupted). Part B: the sampling rule on a toy Markov chain against exact
probabilities (chi-square), plus a control showing the test catches the resample-from-p mistake. Part C: speculative
vs plain sampling with the model, tokens 1-3. Part D: a first speed look per group at batch 1 and 16, each prompt
generating its clean answer length.

## Step 3: parallel efficiency on the GPU (hpc_bench.py, plot_hpc.py)

```bash
pip install matplotlib                        # once, for the figures
python hpc_bench.py                           # ~25 min -> results/hpc/
python plot_hpc.py                            # figures/*.pdf, tables/*.tex
```

| part | what it measures | output |
|---|---|---|
| A | memory bandwidth, bf16 matmul FLOP/s, cost of one Python-launched op and of one GPU->CPU sync | `gpu_peaks.json` |
| B | one pass T(B, k) at a 512-token context: forward, draft heads, full pass inside generation; FLOPs, bytes, achieved TFLOP/s and GB/s, FLOP/byte | `cost_table.csv`, `fig_roofline` |
| C | ms per pass from Hugging Face (DynamicCache + sdpa) through GQA fold, preallocated cache and fused heads; plain, padded plain, k=3 | `ablation.csv`, `tab_ablation.tex` |
| D | end to end per group x batch 1/4/16/64 x k 0..4, clean answer lengths; Hugging Face plain as the reference; TTFT vs generation, stragglers, out-of-memory | `sweep.csv`, `fig_gains`, `fig_speedup`, `tab_sweep.tex` |
| E | profiler over whole generations: GPU ms per pass and each part's share of CPU time (draft / verify / logits / accept / bookkeeping / sync), GPU busy | `breakdown.csv`, `fig_breakdown`, `tab_breakdown.tex`, `traces/*.json.gz` |
| F | passes predicted by replaying the acceptance traces vs passes measured live (batch 1) | `simulator.csv` |
| - | hardware, peaks, software, model, heads, engine, workload | `tab_config.tex` |

The decoder now runs all heads as one matrix multiply for their residual blocks and one for their output layer
(`fused=True`, heads with one residual block); the output is unchanged (tested).

Notes on reading the results: `fig_speedup` shows the best *speculative* k (k >= 1), so a value below 1 means
speculation is slower than plain decoding there; the profiler roughly doubles CPU-side times, so the breakdown
uses each part's share of CPU time scaled to the wall time measured without the profiler. Traces are written
gzip-compressed (`.json.gz`); Perfetto opens them directly, or `gunzip -k` them first.

## Step 4: adaptive draft length (controller.py, sim_controller.py, bench_controller.py)

```bash
python sim_controller.py        # ~3 min -> results/controller/controller_config.json, sim.csv, sim_predictions.csv
python bench_controller.py      # ~45 min -> results/controller/controller_bench.csv, controller_jobs.csv
python plot_hpc.py              # adds fig_controller, fig_controller_eff, tab_controller.tex, tab_efficiency.tex
```

Before every pass the decoder asks a controller for k (0 = plain step). The controller sees the batch size and,
after each pass, how many running rows accepted 0..k drafts; that histogram rides in the decoder's one existing
GPU->CPU synchronisation, so a controller adds no synchronisation. The adaptive controller estimates each head's
conditional acceptance (a lower confidence bound, with a prior), turns it into expected tokens per pass, and
divides by the measured cost of a pass T(B, k) from `results/hpc/cost_table.csv`: it picks the k with the most
expected tokens per millisecond, moving one step at a time (slow to add a head, quick to drop one).

One measured cost matters: once a batch with several rows has made one speculative pass, its rows differ in
length and every later plain pass needs the per-row (masked) path, which is slower than the lockstep plain path.
`sim_controller.py` Part 0 measures that cost per batch size, and the controller only explores (probes one more
head) when the batch has already diverged or has a single row.

| script | part | what | output |
|---|---|---|---|
| `sim_controller.py` | 0 | ms of a plain pass after the rows of a batch diverge (GPU, ~1 min) | `controller_config.json` |
| | 1 | tune the adaptive controller's settings on prompts 64+ (acceptance traces x cost table) | `sim.log` |
| | 2 | simulated speedup of every method; best fixed k per batch and per group/batch (lookup tables) | `sim.csv` |
| | 3 | predicted speedups for the prompts the live benchmark uses | `sim_predictions.csv` |
| `bench_controller.py` | - | fixed k 0..4, acceptance-only, lookup by batch, lookup by group+batch, adaptive: same prompts, per group x batch 1/4/16/64, method order rotated per job | `controller_bench.csv`, `controller_jobs.csv`, `fig_controller`, `tab_controller.tex` |

Three strategies, each deciding from different information: **acceptance-only** (the heads: draft more while they
are accurate), **lookup by batch** (the hardware: a fixed k per batch size, chosen offline) and **adaptive** (both:
live acceptance x measured cost). For each, the benchmark reports how well it uses the heads (tokens per pass,
draft hit rate = accepted / drafted) and how well it uses the GPU's work: every pass computes B x (k+1) token
positions, and *work efficiency* is the share that becomes output; the rest are rejected drafts or rows of the
batch that already finished (`controller_efficiency.csv`, `fig_controller_eff`, `tab_efficiency.tex`). Plain
decoding always has the best work efficiency (it drafts nothing), so the "best" choices are made among the
drafting methods; speculation trades wasted work for fewer passes, which pays only while the GPU has spare compute.

The oracle is the fastest fixed k per group and batch size, picked afterwards; a controller that mixes k can
beat it. Confidence intervals are bootstrap 95% over the 16 prompts at batch 1 and over the 4 batches at batch 4; batch
16 and 64 (2 and 1 batches) repeat their batches to 4 timing runs. Within a cell the method order is
counterbalanced (A..Z, then Z..A, starting point moving): every method has the same mean position, so a GPU that
warms up and lowers its clock during a cell cannot favour the method that happens to run first. The log records
the GPU temperature and SM clock at the start and end of each cell (when the driver reports them). `same tokens` compares each method's output with plain decoding (greedy,
bfloat16: kernels differ between k, so a few near-ties can flip; the float32 tests are exact).

## Step 5: serving under load (serve_engine.py, serve_client.py, serve_bench.py)

```bash
python serve_bench.py           # ~55 min -> results/serving/
python plot_hpc.py              # adds fig_serving, fig_ramp, tab_serving.tex, tab_serving_eff.tex
python serve_bench.py --concurrency 1 16 --repeats 1 --no_ramp    # quick look (~10 min)
```

**Processes.** The server (this process) owns the GPU. Client processes (`--clients 4`, standard library only, started
with `spawn`) simulate closed-loop users: each sends a tokenised prompt, waits for the answer, sends the next. All
timestamps are `time.monotonic()`, one system-wide clock on Linux, so client and server times compare directly.

**Continuous batching** (`serve_engine.Engine`). One preallocated KV pool of `slots` rows; the active requests always
occupy rows 0..n-1, so a step runs on exactly n rows with no copy. Every engine iteration: at most one prefill pass
for waiting requests (requests of similar prompt length are prefilled together: length buckets, oldest first), then
one decoding step for all active rows, with k chosen by the controller for the current n. Finished requests leave at
once; the last rows move into the holes (their KV columns only). The number of rows comes from GPU memory: what is
left after the model and 2 GiB for activations, divided by one row (max prompt + 128 + drafts) x 112 KiB per token.
The static baseline (`StaticServer`) waits for a batch and runs it to completion with `SpecDecoder.generate`.

| experiment | what | output |
|---|---|---|
| sweep | regimes short (WikiText + GSM8K) and long (MMLU-Pro + SuperGPQA) x users 1/4/16/64 x {continuous: plain, fixed k=3, lookup, adaptive; static: plain, adaptive}; same requests for every configuration; 2 repeats in mirrored order | `runs.csv`, `requests.csv`, `steps.csv.gz`, `fig_serving`, `tab_serving*.tex` |
| ramp | short regime: 2 users for 100 s, +10 from 20 to 80 s, +36 from 40 to 60 s; plain, fixed k=3, adaptive | `ramp_*.csv`, `fig_ramp` |

Per run: throughput, latency p50/p90/p99 (client send to client receive), time to first token, time per output
token, queueing, mean active rows and k, tokens per row-step, draft hit rate, work efficiency, attention efficiency
(cache columns each row needs / columns read: one view per step for all rows), prefill padding, GPU busy share,
controller cost, rows moved by compaction, Little's law (throughput x mean latency / users, ~1 for closed-loop users).
Requests use prompts 0..63 of each group (not used to tune the controller) and generate their clean answer length.

## Step 5b: two serving fixes, and the same load test again (compare_serving.py)

```bash
python serve_bench.py --out results/serving_v2      # ~55 min; step 5 stays in results/serving
python compare_serving.py --before results/serving --after results/serving_v2
python plot_hpc.py --serving results/serving_v2      # the paper's serving figures from the fixed run
```

What step 5 showed, and what changed:

| problem in step 5 | cause | fix (step 5b) | flag (step 5 behaviour) |
|---|---|---|---|
| at 1 user, continuous batching with plain decoding was 5-10% slower than the static scheduler | the engine waited for the GPU after every step to learn which rows had finished; at batch 1 the GPU is launch-bound, so every wait leaves it idle | a plain step needs no answer from the GPU: every row gains exactly one token, so the CPU knows the lengths and the finished rows and keeps queuing work; tokens are read back only when a request finishes | `--elide_sync off` |
| at 64 users (short prompts) the adaptive controller kept the heads off for 85% of the busy steps | the first steps saw a low acceptance (the first tokens of the answers are hard to guess), the cautious estimate switched the heads off, and with the heads off nothing more is measured | while the heads are off, one step with one head every 16 steps (`controller.Adaptive(probe_off=16)`), so the estimate keeps up with the real acceptance | `--probe_off 0` |

Both fixes keep the output exact (self-test, float32). The static scheduler did not change, so its change between
the two runs is the noise floor that `compare_serving.py` reports next to every other change. With the sync on plain
steps removed, the time logged for a plain step is the CPU's time to queue it; GPU time that overlaps shows up in
the next step that synchronises (the CPU can run at most a few steps ahead), so per-run totals are unaffected.

## Step 7: the cost of a pass in context (adaptive_ctx, compare_ctx.py)

The controller of steps 4-5 prices a pass with a table measured at one context (512 tokens). The paper's traffic
model says a pass also reads the KV cache, B x L x 112 KiB, so its time grows with the context L, and a drafted token
reuses that read: drafting costs relatively less at a long context. Step 7 measures the table at two more contexts,
fits a line in L for every (batch, k), and gives the controller the context its attention actually reads (the
longest active row, left padding included).

```bash
mkdir -p results/hpc_ctx256 results/hpc_ctx768
cp results/hpc/gpu_peaks.json results/hpc_ctx256/ && cp results/hpc/gpu_peaks.json results/hpc_ctx768/
python hpc_bench.py --parts B --context 256 --out results/hpc_ctx256     # ~5 min
python hpc_bench.py --parts B --context 768 --out results/hpc_ctx768     # ~5 min
python serve_bench.py --cost results/hpc/cost_table.csv results/hpc_ctx256/cost_table.csv \
    results/hpc_ctx768/cost_table.csv --concurrency 16 64 --policies fixed_0 adaptive adaptive_ctx \
    --static_policies --no_ramp --out results/serving_ctx                  # ~30-45 min
python compare_ctx.py --tables results/hpc/cost_table.csv results/hpc_ctx256/cost_table.csv \
    results/hpc_ctx768/cost_table.csv --serving results/serving_ctx
```

| policy | prices a pass at | used in |
|---|---|---|
| `adaptive` | the reference table (512 tokens), whatever the context | steps 4-5 |
| `adaptive_ctx` | the line T(B, k, L) at the context the pass reads | step 7 |

`compare_ctx.py` checks the lines honestly (fit on all contexts but one, predict the one left out), reports the
relative cost of drafting, T(B, k, L) / T(B, 0, L), at every context, and compares adaptive and adaptive_ctx run in
the same session (mirrored order, two repeats) next to the spread between repeats. The plain-step times in the step
5b step logs are the CPU's queueing time (no sync), so per-step costs come from these tables, not from those logs.

