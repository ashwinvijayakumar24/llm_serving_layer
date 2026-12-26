#!/bin/bash
# M0: does vLLM (pinned version) serve SmolVLM2 with an image?
# Artifacts: results/vlm/m0/<GPU>/vllm_smoke/.
#
#   mkdir -p logs && sbatch scripts/vlm/m0_vllm_smoke.sbatch
#SBATCH --job-name=vlm_m0_vllm
#SBATCH --account=paceship-simpliearn
#SBATCH --qos=embers
#SBATCH --partition=gpu-l40s
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
STORE=$HOME/ps-simpliearn-0
export HF_HOME=$STORE/.hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
module load cuda/12.9.1
# FlashInfer compiles its sampling kernel on first use and calls `ninja` by bare
# name; the tool lives in the vLLM environment, which is never activated here
# (docs/vlm/FINDINGS.md V-015). The build cache stays out of the 20 GB home.
export PATH=$PATH:$STORE/envs/vlm-vllm/bin
export FLASHINFER_WORKSPACE_BASE=$STORE/.flashinfer_cache
cd "$SLURM_SUBMIT_DIR"
PY=$STORE/envs/vlm-vllm/bin/python
W=${W:-$STORE/models/SmolVLM2-2.2B-Instruct}
IMAGES=${IMAGES:-$STORE/datasets/coco/val2017}
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
OUT=results/vlm/m0/$GPU
mkdir -p "$OUT/vllm_smoke" logs
echo "=== job $SLURM_JOB_ID qos ${SLURM_JOB_QOS:-?} node $(hostname) gpu $GPU sha $(git rev-parse --short HEAD) ==="
"$PY" scripts/vlm/vllm_smoke.py --weights "$W" --images "$IMAGES" \
    --reference "$OUT/reference_fp16.json" --out "$OUT/vllm_smoke"
RC=$?
echo "=== vlm_m0_vllm done rc=$RC ==="
echo JOB_DONE
exit $RC
