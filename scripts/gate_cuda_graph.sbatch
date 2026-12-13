#!/bin/bash
# Phase 0.5: CUDA-graph decode gate + speed, 1B and 8B, one GPU.
#   sbatch scripts/gate_cuda_graph.sbatch                                  (H200)
#   sbatch --partition=gpu-l40s --gres=gpu:l40s:1 --cpus-per-task=4 scripts/gate_cuda_graph.sbatch
#SBATCH --job-name=gate_cuda_graph
#SBATCH --account=paceship-simpliearn
#SBATCH --qos=embers
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/gate_cuda_graph_%j.out
#SBATCH --error=logs/gate_cuda_graph_%j.out
set -u
module load cuda/12.9.1
module load anaconda3
conda activate llm
cd "${SLURM_SUBMIT_DIR}"
export HF_HUB_OFFLINE=1
export PYTHONPATH="${SLURM_SUBMIT_DIR}:${SLURM_SUBMIT_DIR}/vendor/llm_inference_engine:${PYTHONPATH:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "=== job ${SLURM_JOB_ID} node $(hostname) sha $(git rev-parse --short HEAD) ==="
for W in "$HOME/ps-simpliearn-0/llm_inference_engine/weights" \
         "$HOME/ps-simpliearn-0/weights/Llama-3.1-8B-Instruct"; do
    python scripts/gate_cuda_graph.py --weights "$W" --out results/p05_cuda_graph || echo "!!! FAILED $W"
done
