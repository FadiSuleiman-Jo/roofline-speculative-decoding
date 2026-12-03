# Roofline-Guided Speculative Decoding With an Adaptive Multi-Token Prediction Controller

Code and raw results for COSC 738 (High Performance Computing), Project 7, Khalifa University.
Author: Fadi Suleiman.

Four multi-token prediction (MTP) draft heads are trained on a frozen Qwen3-1.7B-Base and used for
speculative decoding on a single 12 GB RTX 3060. The project measures when drafting pays on this GPU
(roofline, arithmetic intensity, launch overhead), removes three batch-dependent costs from the
Hugging Face decoding loop, and chooses the number of heads before every step with a controller that
weighs the live acceptance of the heads against a measured step cost T(B, k). A multi-process server
with continuous batching then tests the system under load.


## Main results

| Result | Value | Where |
|---|---|---|
| Engine fixes, padded step at batch 64 | 153.3 ms -> 45.1 ms (3.4x) | Table 3 |
| Controller vs. plain decoding, 14 cells | 1.21x (geometric mean), worst cell 1.00x | Table 4 |
| Controller vs. best fixed length in hindsight | 99.1% | Table 4 |
| Best fixed length (k=3) at batch 64 | 0.66x | Table 4 |
| Continuous batching + controller vs. static batching, 64 users | 1.24x throughput, 41% lower median latency | Table 5 |
| Sampler correctness | float32 output identical to plain decoding (384/384 tokens); chi-square tests passed | Table 2 |

Table and figure numbers refer to the project paper. All numbers come from the files in `results/`; the
map below says which file and which script.

## Repository layout

| Path | Contents |
|---|---|
| `*.py` | the code (one script per stage; see the pipeline below) |
| `selftest.py` | 54 checks of every stage on a tiny random Qwen3 model; no download, about 2-3 minutes |
| `make_figures.sh` | one command that rebuilds the paper's figures and tables from `results/` |
| `make_tables.py` | the LaTeX bodies of the paper's tables, from `results/` (standard library only) |
| `results/` | raw results of every run used in the paper: CSV tables, logs, run metadata (arguments, hardware, model revision), profiler traces |
| `docs/DEVELOPMENT.md` | detailed notes on every stage, written while the project was built |
| `requirements.txt`, `requirements.lock` | direct dependencies, and every package pinned as used for the paper |

## Hardware and software

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3060, 12 GB, under WSL2 on Windows; PyTorch capped at 10.46 GiB |
| Software | Python 3.12.7, PyTorch 2.14.1 (CUDA 13.0), Transformers 5.22.2, Datasets 5.2.0 |
| Model | `Qwen/Qwen3-1.7B-Base` at revision `ea980cb0a6c2ae4b936e82123acc929f1cec04c1`, bfloat16, frozen |
| Training data | FineWeb-Edu `sample-10BT` (20.0M tokens) with the WikiText-103 and GSM8K training splits; 25.0M tokens in all |

Every result folder holds a `*_meta.json` with the exact arguments, hardware and model revision of its run.

## Reproducing the results

### 1. Figures and tables from the saved results (no GPU, about a minute)

```bash
pip install numpy matplotlib
bash make_figures.sh
```

This writes every figure to `figures/` (Fig. 2 is `fig_roofline.pdf`, Fig. 3 is `fig_ramp.pdf`) and the
paper's tables to `tables/paper/`. The scripts that read results use only the Python standard library
plus matplotlib.

### 2. Setup for the GPU runs

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.lock        # or: pip install -r requirements.txt
python selftest.py                      # expect: self-test: 54/54 checks passed
```

### 3. Trained heads

Training takes 5.25 h on the RTX 3060. To skip it, download `teacher_kl_ml_final.pt` from the
repository's Releases page and place it at `runs/night1/teacher_kl_ml/final.pt`, the default path of
every script.

### 4. The full pipeline

Each command writes the folder of `results/` named on its right. Times are on the RTX 3060.

```bash
python download_model.py            # base model (3.4 GB), pinned revision        -> models/
python prepare_data.py              # training mixture, 1M tokens held out         -> data/
python make_eval_sets.py            # 4 prompt groups, greedy answers (~20 min)    -> data/eval_sets.pt
python build_head_vocab.py          # output vocabulary of the heads               -> vocab/
python train_heads.py --out runs/night1 --max_tokens 25M --time_budget_hours 8.5 \
    --variants raw_ce self_ce teacher_kl teacher_kl_ml teacher_kl_deep   # 5.25 h -> runs/night1
#   (its logs and config are copied in results/training; the checkpoints stay in runs/, see step 3)
python eval_heads.py --run runs/night1 --out results/eval_clean          # acceptance traces

python bench_baseline.py --skip_check --out results/baseline   # Hugging Face plain decoding, verify cost
python test_decoder.py              # sampler tests, Table 2 (~10 min)             -> results/decoder
python profile_attention.py --verify_cost results/baseline/verify_cost.csv   # GQA copy, Section IV (~10 min) -> results/profile
python hpc_bench.py                 # roofline, ablation, sweep, profile (~25 min) -> results/hpc

python sim_controller.py            # tunes the controller on held-out prompts (~3 min) -> results/controller
python bench_controller.py          # all draft-length methods, Table 4 (~40 min)       -> results/controller

python serve_bench.py --elide_sync off --probe_off 0 --out results/serving   # first load test (before the two fixes)
python serve_bench.py --out results/serving_v2                                # Table 5, Fig. 3 (~50 min)
python compare_serving.py           # before vs. after the two fixes, Section VI-C  -> results/serving_compare

# context-dependent cost, Section VII-B
mkdir -p results/hpc_ctx256 results/hpc_ctx768
cp results/hpc/gpu_peaks.json results/hpc_ctx256/ && cp results/hpc/gpu_peaks.json results/hpc_ctx768/
python hpc_bench.py --parts B --context 256 --out results/hpc_ctx256     # ~5 min
python hpc_bench.py --parts B --context 768 --out results/hpc_ctx768     # ~5 min
python serve_bench.py --cost results/hpc/cost_table.csv results/hpc_ctx256/cost_table.csv \
    results/hpc_ctx768/cost_table.csv --concurrency 16 64 --policies fixed_0 adaptive adaptive_ctx \
    --static_policies --no_ramp --out results/serving_ctx                 # ~30-45 min
python compare_ctx.py --tables results/hpc/cost_table.csv results/hpc_ctx256/cost_table.csv \
    results/hpc_ctx768/cost_table.csv --serving results/serving_ctx

bash make_figures.sh
```

Timings vary between sessions: small-batch step times by up to 15%, and the gains at 64 users by
several percent (Section VIII of the paper). Under WSL2, a full GPU spills into system memory instead of
failing, so every script caps PyTorch's memory and records out-of-memory runs as `OOM`.

## Where each result in the paper comes from

| Paper | Files in `results/` | Script |
|---|---|---|
| Table 1 | `hpc/gpu_peaks.json`, `training/training_cost.json`, `training/config.json` | `hpc_bench.py` (part A), `train_heads.py` |
| Table 2 | `decoder/decoder_tests.log` | `test_decoder.py` |
| Eq. (1)-(2), Section III-B | `hpc/cost_table.csv`, `hpc/gpu_peaks.json` | `hpc_bench.py` (parts A, B) |
| Fig. 2 | `hpc/cost_table.csv`, `hpc/gpu_peaks.json`, `hpc/ablation.csv` | `plot_hpc.py` |
| Section III-C (GPU idle time) | `hpc/breakdown.csv`, `hpc/hpc.log`, `hpc/traces/*.json.gz` | `hpc_bench.py` (part E) |
| Table 3, Section IV | `hpc/ablation.csv`, `profile/` (traces of the KV-cache copy) | `hpc_bench.py` (part C), `profile_attention.py` |
| Table 4, Section V | `controller/controller_bench.csv`, `controller_bench.log`, `controller_jobs.csv` | `sim_controller.py`, `bench_controller.py` |
| Table 5, Section VI | `serving_v2/runs.csv`, `serving_v2/steps.csv.gz`, `serving_v2/serving.log` | `serve_bench.py` |
| Fig. 3 | `serving_v2/ramp_runs.csv`, `ramp_steps.csv`, `ramp_requests.csv` | `serve_bench.py`, `plot_hpc.py` |
| Section VI-C | `serving_compare/compare.log` (`serving/` before, `serving_v2/` after) | `compare_serving.py` |
| Table 6 | `hpc/sweep.csv`, `serving_v2/runs.csv` | `make_tables.py` |
| Section VII-B | `hpc_ctx256/`, `hpc_ctx768/`, `serving_ctx/` | `hpc_bench.py`, `serve_bench.py`, `compare_ctx.py` |
| Head acceptance per dataset | `eval_clean/eval.csv`, `eval_clean/summary.md`, `training/eval.csv` | `eval_heads.py`, `train_heads.py` |
| Hugging Face baseline (plain decoding) | `baseline/baseline_ar.csv`, `baseline/verify_cost.csv` | `bench_baseline.py` |

Profiler traces are gzip-compressed Chrome traces; open them in https://ui.perfetto.dev.

## License

MIT; see `LICENSE`. The base model (Apache 2.0) and the datasets are downloaded from Hugging Face and are
not part of this repository.
