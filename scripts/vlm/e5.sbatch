#!/bin/bash
# E5: when the prefix cache reuses an image's KV, and prefix cache against image cache.
# Artifacts: results/vlm/E5/<GPU>/<arm>/<point>.json, one file per point.
#
#   mkdir -p logs && sbatch scripts/vlm/e5.sbatch
#   POINTS=a,b sbatch --export=ALL scripts/vlm/e5.sbatch     # a subset of points
#
# Resumable: points that already have a complete file are skipped, so after an
# interruption submit the same file again (scripts/vlm/run_experiment.sh).
# The time limit stays at or under one hour, the window in which an embers job
# is not stopped for a paying one.
#SBATCH --job-name=vlm_e5
#SBATCH --account=paceship-simpliearn
#SBATCH --qos=embers
#SBATCH --partition=gpu-l40s
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export EXP=E5 ENGINES="${ENGINES:-ours}" BUDGET_S="${BUDGET_S:-3000}"
exec bash scripts/vlm/run_experiment.sh
