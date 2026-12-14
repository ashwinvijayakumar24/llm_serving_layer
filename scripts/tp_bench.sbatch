#!/bin/bash
# Phase 1A benchmark: one 8B model served at tp=1, 2, 4 on one node, same
# open-loop sweep, SLO FIXED across arms. Run once on NVLink (H100/H200) and
# once on PCIe (L40S); results/p1a_tp/serving/<GPU>/.
#   sbatch --partition=gpu-h200 --gres=gpu:h200:4 scripts/tp_bench.sbatch
#   sbatch --partition=gpu-l40s --gres=gpu:l40s:4 --cpus-per-task=16 scripts/tp_bench.sbatch
#SBATCH --job-name=tp_bench
#SBATCH --account=paceship-simpliearn
#SBATCH --qos=embers
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:h200:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=03:00:00
#SBATCH --output=logs/tp_bench_%j.out
#SBATCH --error=logs/tp_bench_%j.out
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
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
OUT="results/p1a_tp/serving/${GPU}"
mkdir -p "$OUT" logs
nvidia-smi topo -m | tee "$OUT/topo_${SLURM_JOB_ID}.txt"
echo "=== job ${SLURM_JOB_ID} node $(hostname) gpu ${GPU} sha $(git rev-parse --short HEAD) ==="
PORT=9${SLURM_JOB_ID: -3}
URL="http://127.0.0.1:${PORT}/v1/chat/completions"
start_server () {
    echo "--- starting server ($1) ---"
    env "${@:2}" python3 -m uvicorn serving.server.app:build_default_app \
        --factory --host 127.0.0.1 --port "${PORT}" --log-level warning \
        > "logs/server_tp_${1}_${SLURM_JOB_ID}.log" 2>&1 &
    SERVER_PID=$!
    for i in $(seq 1 600); do
        curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null 2>&1 && { echo "up after ${i}s"; return 0; }
        kill -0 "$SERVER_PID" 2>/dev/null || { echo "FATAL: server died"; tail -40 "logs/server_tp_${1}_${SLURM_JOB_ID}.log"; return 1; }
        sleep 1
    done
    echo "FATAL: not healthy in 600s"; return 1
}
stop_server () {
    [ -n "${SERVER_PID:-}" ] && { kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; }
    SERVER_PID=""; sleep 5
    pkill -u "$USER" -f "serving.executor.tp" 2>/dev/null || true
}
trap stop_server EXIT
for TP in ${TPS:-1 2 4}; do
    start_server "tp${TP}" SERVING_TP="$TP" CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((TP-1)))" || continue
    curl -s "http://127.0.0.1:${PORT}/health" | python -c "import json,sys; d=json.load(sys.stdin); print('capabilities', json.dumps(d['capabilities']))"
    python3 -m bench.run_p2 --url "$URL" --label "tp${TP}" --results-dir "$OUT" \
        --rates "${RATES:-1,2,4,8,12,16,24}" --duration "${DURATION:-40}" --warmup 10 --drain 10 \
        --prompt-tokens "${PROMPT_TOKENS:-512}" --prompt-unit "${PROMPT_UNIT:-token}" --max-tokens "${MAX_TOKENS:-128}" \
        --slo-ttft-ms "${SLO_TTFT_MS:-1000}" --slo-itl-ms "${SLO_ITL_MS:-100}" \
        --seed 20261213 || echo "!!! sweep failed tp=${TP}"
    grep -E "config:|WARNING" "logs/server_tp_tp${TP}_${SLURM_JOB_ID}.log" | head -5
    stop_server
done
ls -1 "$OUT" | tail -40
echo "=== tp_bench done ==="
