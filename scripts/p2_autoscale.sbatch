#!/bin/bash
# Phase 2 autoscaling comparison: the same load profile (bench/run_autoscale.py)
# against a fleet router whose ProcessOrchestrator starts REAL replica processes
# (Llama 3.2 1B) on GPU slots. Arms: static-min, static-max, rate, queue, kv.
#
# Default: 4 slots on ONE H200 (SLOTS=0,0,0,0). Replicas then share the GPU's
# compute; on a launch-bound GPU (results/p04_profile: 74-81% idle for 1B eager)
# extra processes do add real throughput, but less than extra GPUs would. A
# one-GPU-per-replica run: SLOTS=0,1,2,3 --gres=gpu:l40s:4 --partition=gpu-l40s.
#   sbatch scripts/p2_autoscale.sbatch
#SBATCH --job-name=p2_autoscale
#SBATCH --account=paceship-simpliearn
#SBATCH --qos=embers
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:30:00
#SBATCH --output=logs/p2_autoscale_%j.out
#SBATCH --error=logs/p2_autoscale_%j.out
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
export SERVING_KV_BLOCKS="${KV_BLOCKS:-4096}"
SLOTS="${SLOTS:-0,0,0,0}"
NMAX=$(echo "$SLOTS" | tr ',' '\n' | wc -l | tr -d ' ')
ARMS="${ARMS:-static_min static_max rate queue queue_shed kv}"
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
OUT="results/p2_fleet/autoscale/${GPU}_slots${SLOTS//,/}"
mkdir -p "$OUT" logs
PORT=5${SLURM_JOB_ID: -3}
export ROUTER_POLICY="${ROUTER_POLICY:-load_scored}"
export FLEET_ORCHESTRATOR=process FLEET_SLOTS="$SLOTS" FLEET_BASE_PORT=8700
export FLEET_COMMAND="python3 -m uvicorn serving.server.app:build_default_app --factory --host 127.0.0.1 --port {port} --log-level warning"
export FLEET_UP_COOLDOWN_S=15 FLEET_DOWN_COOLDOWN_S=45 FLEET_DOWN_WINDOW_S=60 FLEET_TICK_S=1
echo "=== job ${SLURM_JOB_ID} node $(hostname) gpu ${GPU} sha $(git rev-parse --short HEAD) slots ${SLOTS} policy ${ROUTER_POLICY} ==="
for ARM in $ARMS; do
    case $ARM in
        static_min) SIG=static; MIN=1; MAX=1; INIT=1; TGT=1 ;;
        static_max) SIG=static; MIN=$NMAX; MAX=$NMAX; INIT=$NMAX; TGT=1 ;;
        rate)       SIG=rate;   MIN=1; MAX=$NMAX; INIT=1; TGT=${RATE_TARGET:-5} ;;
        queue)      SIG=queue;  MIN=1; MAX=$NMAX; INIT=1; TGT=${QUEUE_TARGET:-2} ;;
        queue_shed) SIG=queue_shed; MIN=1; MAX=$NMAX; INIT=1; TGT=${QUEUE_TARGET:-2} ;;
        kv)         SIG=kv;     MIN=1; MAX=$NMAX; INIT=1; TGT=${KV_TARGET:-0.5} ;;
    esac
    FLEET_SIGNAL=$SIG FLEET_MIN=$MIN FLEET_MAX=$MAX FLEET_INITIAL=$INIT FLEET_TARGET=$TGT \
    FLEET_LOG_DIR="logs/fleet_${SLURM_JOB_ID}_${ARM}" \
        python3 -m uvicorn serving.fleet.app:build_fleet_router --factory --host 127.0.0.1 \
        --port "$PORT" --log-level warning > "logs/p2a_router_${ARM}_${SLURM_JOB_ID}.log" 2>&1 &
    RPID=$!
    # wait until the initial replicas are READY
    for i in $(seq 1 600); do
        n=$(curl -sf "http://127.0.0.1:$PORT/fleet" | python -c "import json,sys; print(sum(r['state']=='ready' for r in json.load(sys.stdin)['replicas']))" 2>/dev/null || echo 0)
        [ "$n" -ge "$INIT" ] && break; sleep 1
    done
    echo "--- arm $ARM signal=$SIG target=$TGT min=$MIN max=$MAX (ready after ${i}s) ---"
    python3 -m bench.run_autoscale --url "http://127.0.0.1:$PORT" --label "$ARM" --out "$OUT" \
        --gpu-dollars-per-hour "${GPU_DOLLARS:-2.0}" || echo "!!! $ARM failed"
    kill $RPID; wait $RPID 2>/dev/null
    pkill -f "build_default_app --factory --host 127.0.0.1 --port 87" ; sleep 5
done
ls "$OUT"
echo "=== p2_autoscale done ==="
