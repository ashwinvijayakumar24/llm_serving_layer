#!/bin/bash
# Phase 0.4 step-time profile on 1 GPU, 1B and 8B. The artifact names the GPU.
# Always request a TYPED gpu: a generic gpu:1 lets the cluster's submit plugin add the
# V100 partition (job 17081746 landed on a V100). L40S allows <= 4 CPUs/GPU.
#   sbatch --partition=gpu-h200 --gres=gpu:h200:1 scripts/profile_step.sbatch
#   sbatch --partition=gpu-l40s --gres=gpu:l40s:1 --cpus-per-task=4 scripts/profile_step.sbatch
#SBATCH --job-name=profile_step
#SBATCH --account=paceship-simpliearn
#SBATCH --qos=embers
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/profile_step_%j.out
#SBATCH --error=logs/profile_step_%j.out
set -u
module load cuda/12.9.1
module load anaconda3
conda activate llm
cd "${SLURM_SUBMIT_DIR}"
export HF_HUB_OFFLINE=1
export PYTHONPATH="${SLURM_SUBMIT_DIR}:${SLURM_SUBMIT_DIR}/vendor/llm_inference_engine:${PYTHONPATH:-}"
mkdir -p logs results/p04_profile
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm --format=csv
echo "=== job ${SLURM_JOB_ID} node $(hostname) sha $(git rev-parse --short HEAD) ==="
for W in "$HOME/ps-simpliearn-0/llm_inference_engine/weights" \
         "$HOME/ps-simpliearn-0/weights/Llama-3.1-8B-Instruct"; do
    python scripts/profile_step.py --weights "$W" --out results/p04_profile || echo "!!! FAILED $W"
done
