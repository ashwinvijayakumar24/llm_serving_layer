#!/bin/bash
# CUDA graphs under tensor parallelism: tp=1 and tp=2, eager vs graphs, 8B and 3B.
# Each rank captures its shard's decode graphs WITH the NCCL all-reduces inside,
# so a replay is one launch per rank instead of ~10 per layer plus 2 collectives
# per layer. Gate: tokens vs the tp=1 eager reference (>= 6/8 exact, first 16
# all agree) and decode step latency at batch 1/16/64. Artifacts: results/p1a_tp/.
#   sbatch scripts/tp_graph_gate.sbatch
#SBATCH --job-name=tp_graph
#SBATCH --account=paceship-simpliearn
#SBATCH --qos=embers
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=logs/tp_graph_%j.out
#SBATCH --error=logs/tp_graph_%j.out
set -u
module load cuda/12.9.1
module load anaconda3
conda activate llm
cd "${SLURM_SUBMIT_DIR}"
source scripts/gpu_preflight.sh
gpu_preflight || { echo "=== aborting: allocated GPU is not empty ==="; exit 3; }
export HF_HUB_OFFLINE=1
export PYTHONPATH="${SLURM_SUBMIT_DIR}:${SLURM_SUBMIT_DIR}/vendor/llm_inference_engine:${PYTHONPATH:-}"
W3B="$HOME/ps-simpliearn-0/weights/Llama-3.2-3B-Instruct"
W8B="$HOME/ps-simpliearn-0/weights/Llama-3.1-8B-Instruct"
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
OUT="results/p1a_tp/${GPU}/graphs"
mkdir -p "$OUT" logs
nvidia-smi topo -m | tee "$OUT/topo_${SLURM_JOB_ID}.txt"
echo "=== job ${SLURM_JOB_ID} node $(hostname) gpu ${GPU} sha $(git rev-parse --short HEAD) ==="
FAIL=0
run() { echo; echo ">>> $*"; "$@" || { echo "!!! FAILED: $*"; FAIL=1; }; }
for W in "$W8B" "$W3B"; do
    for TP in ${TPS:-1 2}; do
        run timeout 1500 torchrun --standalone --nproc-per-node "$TP" scripts/gate_model.py \
            --weights "$W" --mode tp --out "$OUT"
        run timeout 1500 torchrun --standalone --nproc-per-node "$TP" scripts/gate_model.py \
            --weights "$W" --mode tp --graphs --out "$OUT"
    done
done
echo "=== tp_graph done FAIL=${FAIL} ==="
exit $FAIL
