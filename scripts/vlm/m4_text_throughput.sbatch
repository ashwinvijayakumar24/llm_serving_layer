#!/bin/bash
# M4, second criterion: text-only throughput within 2% of the code before the
# VLM work. Serves Llama-3.2-3B-Instruct from the pre-VLM commit and from this
# checkout in turn (three rounds, alternating) under the same closed-loop load.
# The pre-VLM tree is a git worktree in scratch; it shares this checkout's
# vendored engine (the submodule commit did not change).
# Artifacts: results/vlm/m4/<GPU>/text_throughput.json and one server log per run.
#
#   mkdir -p logs && sbatch scripts/vlm/m4_text_throughput.sbatch
#SBATCH --job-name=vlm_m4_text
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
STORE=$HOME/ps-simpliearn-0
export HF_HOME=$STORE/.hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
module load cuda/12.9.1
cd "$SLURM_SUBMIT_DIR"
PY=$STORE/envs/vlm/bin/python
W=${W:-$STORE/models/Llama-3.2-3B-Instruct}
OLD_SHA=${OLD_SHA:-6503ec8}
OLD=${OLD:-$STORE/vlm_scratch/pre_vlm_tree}
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
OUT=results/vlm/m4/$GPU
mkdir -p "$OUT" logs
echo "=== job $SLURM_JOB_ID qos ${SLURM_JOB_QOS:-?} node $(hostname) gpu $GPU sha $(git rev-parse --short HEAD) old $OLD_SHA ==="
nvidia-smi --query-gpu=name,memory.total --format=csv
if [ ! -e "$OLD/serving" ]; then
    git worktree add --detach "$OLD" "$OLD_SHA" || { echo "!!! could not create $OLD"; exit 1; }
fi
[ -e "$OLD/vendor/llm_inference_engine/pyproject.toml" ] || {
    rmdir "$OLD/vendor/llm_inference_engine" 2>/dev/null
    ln -s "$PWD/vendor/llm_inference_engine" "$OLD/vendor/llm_inference_engine"; }
echo "old tree at $(git -C "$OLD" rev-parse --short HEAD)"
FAIL=0
"$PY" scripts/vlm/text_throughput.py --old "$OLD" --weights "$W" --out "$OUT" \
    --port "${PORT:-8078}" || FAIL=1
echo "=== vlm_m4_text done FAIL=$FAIL ==="
echo JOB_DONE
exit $FAIL
