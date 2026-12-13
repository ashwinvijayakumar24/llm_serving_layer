#!/bin/bash
# Phase 2 routing crossover: 5 policies x working-set ratios x loads, N replicas of
# Llama 3.2 1B, each with a CAPPED KV pool so the ratios are reachable.
# Every (ratio, policy) arm gets FRESH replicas: a cache warmed by one policy must
# not carry into the next.
#
# Default: 4 replicas sharing ONE H200 (SLOTS=0,0,0,0). They share its compute, so
# replica latencies are coupled; cache-hit behaviour (the subject) is not. A
# one-GPU-per-replica run: SLOTS=0,1,2,3 with --gres=gpu:l40s:4 (or h200:4).
#   sbatch scripts/p2_routing_sweep.sbatch
#SBATCH --job-name=p2_routing
#SBATCH --account=paceship-simpliearn
#SBATCH --qos=embers
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/p2_routing_%j.out
#SBATCH --error=logs/p2_routing_%j.out
set -u
module load cuda/12.9.1
module load anaconda3
conda activate llm
cd "${SLURM_SUBMIT_DIR}"
source scripts/gpu_preflight.sh
gpu_preflight || { echo "=== aborting: allocated GPU is not empty ==="; exit 3; }
export HF_HUB_OFFLINE=1
export PYTHONPATH="${SLURM_SUBMIT_DIR}:${SLURM_SUBMIT_DIR}/vendor/llm_inference_engine:${PYTHONPATH:-}"
export LLM_WEIGHTS_PATH="${LLM_WEIGHTS_PATH:-$HOME/ps-simpliearn-0/llm_inference_engine/weights}"
export SERVING_REQUIRE_FLASHINFER=1
SLOTS="${SLOTS:-0,0,0,0}"
KV_BLOCKS="${KV_BLOCKS:-1024}"          # x16 = 16,384 tokens per replica
RATIOS="${RATIOS:-0.25,1,4,8}"   # 16 needs ~85 prefixes: too many to all appear in one window (R14)
POLICIES="${POLICIES:-least_outstanding prefix_aware consistent_hash bounded_load_hash load_scored}"
LOADS="${LOADS:-6,12,24}"
PREFIX_GEN_TOKENS="${PREFIX_GEN_TOKENS:-1024}"
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
NREP=$(echo "$SLOTS" | tr ',' '\n' | wc -l | tr -d ' ')
OUT="results/p2_fleet/routing/${GPU}_x${NREP}_slots${SLOTS//,/}"
mkdir -p "$OUT" logs
echo "=== job ${SLURM_JOB_ID} node $(hostname) gpu ${GPU} sha $(git rev-parse --short HEAD) slots ${SLOTS} ==="

# Model tokens per generator token: the ratio is defined on what the KV pool holds.
EXPANSION=$(python - <<'PY'
import os, random
from transformers import AutoTokenizer
from bench.driver_common import prompt_text_from_ids
tok = AutoTokenizer.from_pretrained(os.environ["LLM_WEIGHTS_PATH"])
r = random.Random(0)
ids = [r.randrange(1000, 120000) for _ in range(4096)]
print(round(len(tok(prompt_text_from_ids(ids))["input_ids"]) / len(ids), 3))
PY
)
echo "token expansion: ${EXPANSION} model tokens per generator token"
REPLICA_KV_TOKENS=$((KV_BLOCKS * 16))

start_replicas() {
    PIDS=(); URLS=""
    i=0
    for s in ${SLOTS//,/ }; do
        port=$((8400 + i))
        CUDA_VISIBLE_DEVICES=$s SERVING_KV_BLOCKS=$KV_BLOCKS SERVING_PREFIX_CACHE=1 \
            python3 -m uvicorn serving.server.app:build_default_app --factory \
            --host 127.0.0.1 --port $port --log-level warning \
            > "logs/p2r_rep${i}_${SLURM_JOB_ID}.log" 2>&1 &
        PIDS+=($!); URLS="${URLS:+$URLS,}http://127.0.0.1:$port"; i=$((i+1))
    done
    for u in ${URLS//,/ }; do
        for t in $(seq 1 300); do curl -sf "$u/health" >/dev/null 2>&1 && break; sleep 1; done
    done
}
stop_all() { kill "${PIDS[@]}" ${RPID:-} 2>/dev/null; wait 2>/dev/null; sleep 3; }

for R in ${RATIOS//,/ }; do
  for P in $POLICIES; do
    echo "--- ratio $R policy $P ---"
    start_replicas
    ROUTER_POLICY=$P ROUTER_REPLICAS=$URLS python3 -m uvicorn scripts._router_entry:app \
        --factory --host 127.0.0.1 --port 8499 --log-level warning \
        > "logs/p2r_router_${SLURM_JOB_ID}.log" 2>&1 &
    RPID=$!
    for t in $(seq 1 60); do curl -sf http://127.0.0.1:8499/health >/dev/null 2>&1 && break; sleep 1; done
    python3 -m bench.run_p5 --single-arm --router "$P=http://127.0.0.1:8499/v1/chat/completions" \
        --replicas "$URLS" --scenarios "ws_$R" --ws-ratios "$RATIOS" \
        --replica-kv-tokens $REPLICA_KV_TOKENS --ws-token-expansion $EXPANSION \
        --shared-prefix-tokens $PREFIX_GEN_TOKENS --prompt-mean $((PREFIX_GEN_TOKENS + 128)) \
        --output-mean 32 --sigma 0.1 --zipf-s 0.6 --loads "$LOADS" \
        --duration 60 --warmup 10 --drain 10 --slo-ttft-ms 1000 --slo-itl-ms 100 \
        --results-dir "$OUT" --label "ws${R}_${P}" 2>&1 \
        > "logs/p2r_bench_${R}_${P}_${SLURM_JOB_ID}.log" 2>&1 || echo "!!! run failed (see logs/p2r_bench_${R}_${P}_${SLURM_JOB_ID}.log)"
    grep -E "^\s+load " "logs/p2r_bench_${R}_${P}_${SLURM_JOB_ID}.log" | head -5
    for u in ${URLS//,/ }; do
        curl -s "$u/health" | python -c "import json,sys; s=json.load(sys.stdin)['scheduler']; print('  replica', s.get('cache_block_hit_rate'), s.get('finished'))" 2>/dev/null
    done
    stop_all
  done
done
ls "$OUT" | wc -l
echo "=== p2_routing done ==="
