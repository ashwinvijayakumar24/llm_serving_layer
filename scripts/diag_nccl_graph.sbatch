#!/bin/bash
# Diagnose the tp=2 CUDA-graph hang: capture a lone all-reduce, 3 capture modes.
#SBATCH --job-name=nccl_graph
#SBATCH --account=paceship-simpliearn
#SBATCH --qos=embers
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=logs/nccl_graph_%j.out
#SBATCH --error=logs/nccl_graph_%j.out
set -u
module load cuda/12.9.1
module load anaconda3
conda activate llm
cd "${SLURM_SUBMIT_DIR}"
source scripts/gpu_preflight.sh
gpu_preflight || exit 3
python -c "import torch; print('torch', torch.__version__, 'nccl', torch.cuda.nccl.version())"
for M in global thread_local relaxed; do
    echo ">>> mode $M"
    timeout 180 torchrun --standalone --nproc-per-node 2 scripts/diag_nccl_graph.py $M 2>&1 \
        | grep -E "rank [01] mode|Error|error" | head -12 || true
    echo "exit ${PIPESTATUS[0]}"
done
