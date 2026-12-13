#!/bin/bash
# Phase 3 + Phase 2 together: agent sessions through the router over 2 replicas
# (Llama 3.1 8B, one H200 each), every replica retaining session KV (PIN, TTL 5 s).
# Retention only pays off if a session's next turn lands on the replica that
# kept its KV, so the routing policy decides whether retention works at all.
#   least_outstanding   session-blind load balancing (turns scatter)
#   consistent_hash     session-sticky, load-blind
#   bounded_load_hash   session-sticky with a load bound (spills when hot)
#   load_scored         prefix hints + reported load (llm-d style)
# The router keys a request by "session:<id>" whenever session_id is present.
#   sbatch scripts/p3_session_routing.sbatch
#SBATCH --job-name=p3_sessroute
#SBATCH --account=paceship-simpliearn
#SBATCH --qos=embers
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=02:00:00
#SBATCH --output=logs/p3_sessroute_%j.out
#SBATCH --error=logs/p3_sessroute_%j.out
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
SLOTS="${SLOTS:-0,1}"
KV_BLOCKS="${KV_BLOCKS:-4096}"
RETENTION="${RETENTION:-pin}"
POLICIES="${POLICIES:-least_outstanding consistent_hash bounded_load_hash load_scored}"
AGENTS="${AGENTS:-16 40}"
REGIME="${REGIME:-medium}"
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
OUT="results/p3_agent/session_routing/${GPU}_slots${SLOTS//,/}_${RETENTION}"
mkdir -p "$OUT" logs
BASE=$((7000 + (${SLURM_JOB_ID} % 100) * 10))
echo "=== job ${SLURM_JOB_ID} node $(hostname) gpu ${GPU} sha $(git rev-parse --short HEAD) slots ${SLOTS} retention ${RETENTION} ==="
start_replicas() {
    PIDS=(); URLS=""; i=0
    for s in ${SLOTS//,/ }; do
        port=$((BASE + 1 + i))
        CUDA_VISIBLE_DEVICES=$s SERVING_KV_BLOCKS=$KV_BLOCKS SERVING_RETENTION=$RETENTION \
            SERVING_PIN_TTL_S=5 python3 -m uvicorn serving.server.app:build_default_app --factory \
            --host 127.0.0.1 --port $port --log-level warning \
            > "logs/p3s_rep${i}_${SLURM_JOB_ID}.log" 2>&1 &
        PIDS+=($!); URLS="${URLS:+$URLS,}http://127.0.0.1:$port"; i=$((i+1))
    done
    for u in ${URLS//,/ }; do
        for t in $(seq 1 600); do curl -sf "$u/health" >/dev/null 2>&1 && break; sleep 1; done
    done
}
stop_all() { kill "${PIDS[@]}" ${RPID:-} 2>/dev/null; wait 2>/dev/null; sleep 5; }
for P in $POLICIES; do
    for N in $AGENTS; do
        echo "--- policy $P agents $N ---"
        start_replicas
        ROUTER_POLICY=$P ROUTER_REPLICAS=$URLS python3 -m uvicorn scripts._router_entry:app \
            --factory --host 127.0.0.1 --port $BASE --log-level warning \
            > "logs/p3s_router_${P}_${SLURM_JOB_ID}.log" 2>&1 &
        RPID=$!
        for t in $(seq 1 60); do curl -sf "http://127.0.0.1:$BASE/health" >/dev/null 2>&1 && break; sleep 1; done
        python3 -m bench.run_agent --url "http://127.0.0.1:$BASE" --replicas "$URLS" \
            --label "$P" --regime "$REGIME" --agents "$N" --duration 180 --warmup 20 \
            --out "$OUT" || echo "!!! $P $N failed"
        curl -s "http://127.0.0.1:$BASE/health" > "$OUT/router_${P}_n${N}.json" 2>/dev/null
        stop_all
    done
done
ls "$OUT"
echo "=== p3_sessroute done ==="
