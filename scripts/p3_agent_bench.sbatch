#!/bin/bash
# Phase 3: session KV retention under agent traffic. Llama 3.1 8B, 1x H200, KV pool
# CAPPED (KV_BLOCKS x 16 tokens) so memory pressure binds at the higher agent count.
# Arms x tool-wait regimes x concurrent agents; the server restarts per arm.
#   sbatch scripts/p3_agent_bench.sbatch
#SBATCH --job-name=p3_agent
#SBATCH --account=paceship-simpliearn
#SBATCH --qos=embers
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=03:30:00
#SBATCH --output=logs/p3_agent_%j.out
#SBATCH --error=logs/p3_agent_%j.out
set -u
module load cuda/12.9.1
module load anaconda3
conda activate llm
cd "${SLURM_SUBMIT_DIR}"
source scripts/gpu_preflight.sh
gpu_preflight || { echo "=== aborting: allocated GPU is not empty ==="; exit 3; }
export HF_HUB_OFFLINE=1
export PYTHONPATH="${SLURM_SUBMIT_DIR}:${SLURM_SUBMIT_DIR}/vendor/llm_inference_engine:${PYTHONPATH:-}"
export LLM_WEIGHTS_PATH="${LLM_WEIGHTS_PATH:-$HOME/ps-simpliearn-0/weights/Llama-3.1-8B-Instruct}"
export SERVING_MODEL_ID=llama-3.1-8b-instruct
export SERVING_REQUIRE_FLASHINFER=1
export SERVING_KV_BLOCKS="${KV_BLOCKS:-4096}"          # 65,536 tokens
# CUDA_GRAPHS=1 LABEL_SUFFIX=_cg: graph decode, for a fair comparison with vLLM
# and SGLang (both capture graphs by default); separate labels keep eager files.
export SERVING_CUDA_GRAPHS="${CUDA_GRAPHS:-0}"
ARMS="${ARMS:-drop pin1 pin5 pin30 offload adaptive}"
REGIMES="${REGIMES:-fast medium slow}"
AGENTS="${AGENTS:-8 24}"
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
OUT="results/p3_agent/${GPU}"
mkdir -p "$OUT" logs
PORT=6${SLURM_JOB_ID: -3}
echo "=== job ${SLURM_JOB_ID} node $(hostname) gpu ${GPU} sha $(git rev-parse --short HEAD) kv_blocks ${SERVING_KV_BLOCKS} cuda_graphs ${SERVING_CUDA_GRAPHS} ==="
for ARM in $ARMS; do
    SLAB=""
    case $ARM in
        pin*)        POL=pin; TTL=${ARM#pin} ;;
        offloadslab) POL=offload; TTL=5; SLAB=${SLAB_GB:-32} ;;   # pinned host slab
        *)           POL=$ARM; TTL=5 ;;
    esac
    SERVING_SWAP_SLAB_GB=$SLAB SERVING_RETENTION=$POL SERVING_PIN_TTL_S=$TTL python3 -m uvicorn serving.server.app:build_default_app \
        --factory --host 127.0.0.1 --port "$PORT" --log-level warning \
        > "logs/p3_server_${ARM}_${SLURM_JOB_ID}.log" 2>&1 &
    PID=$!
    for i in $(seq 1 600); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break; sleep 1; done
    echo "--- arm $ARM (policy $POL ttl $TTL) ---"
    for R in $REGIMES; do
        DUR=150; [ "$R" = slow ] && DUR=240
        for N in $AGENTS; do
            python3 -m bench.run_agent --url "http://127.0.0.1:$PORT" --label "$ARM${SEED:+_s$SEED}${LABEL_SUFFIX:-}" \
                --seed "${SEED:-20261213}" \
                --regime "$R" --agents "$N" --duration "$DUR" --warmup 20 --out "$OUT" \
                || echo "!!! $ARM $R $N failed"
        done
    done
    curl -s "http://127.0.0.1:$PORT/health" > "$OUT/health_${ARM}_${SLURM_JOB_ID}.json"
    kill $PID; wait $PID 2>/dev/null; sleep 5
done
ls "$OUT" | wc -l
echo "=== p3_agent done ==="
