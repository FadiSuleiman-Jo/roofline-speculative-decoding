#!/usr/bin/env bash
# Rebuilds the paper's figures and tables from the saved results in results/.
# No GPU and no model download are needed; it takes a few seconds.
#
#   bash make_figures.sh
#
# Outputs:
#   figures/          every figure (PDF and PNG), including Fig. 2 (fig_roofline) and Fig. 3 (fig_ramp)
#   tables/paper/     the LaTeX bodies of the paper's Tables 1 and 3-6
#   tables/           further tables written by plot_hpc.py
#   build/ctx/        the context analysis of Section VII-B (compare_ctx.log)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}

echo "== 1/3 figures (plot_hpc.py)"
$PY plot_hpc.py --results results/hpc --controller results/controller --serving results/serving_v2 \
    --figures figures --tables tables --ramp_height 2.3

echo "== 2/3 context analysis (compare_ctx.py)"
$PY compare_ctx.py --tables results/hpc/cost_table.csv results/hpc_ctx256/cost_table.csv \
    results/hpc_ctx768/cost_table.csv --serving results/serving_ctx --out build/ctx > /dev/null

echo "== 3/3 paper tables (make_tables.py)"
$PY make_tables.py --out tables/paper

echo "done: figures/, tables/paper/, build/ctx/"
