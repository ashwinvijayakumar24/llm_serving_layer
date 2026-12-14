#!/bin/bash
# Phase 0.5 served: eager vs CUDA-graph decode, one GPU, same open-loop sweep and
# a FIXED SLO, decode-heavy (512 in / 256 out). results/p05_cuda_graph/serving/<GPU>/
#   sbatch scripts/graph_serving_bench.sbatch                                   (H200)
#   TP=2 sbatch --gres=gpu:h200:2 scripts/graph_serving_bench.sbatch           (tensor parallel, -> serving_tp2/)
#   sbatch --partition=gpu-l40s --gres=gpu:l40s:1 --cpus-per-task=4 scripts/graph_serving_bench.sbatch
#SBATCH --job-name=graph_serving
#SBATCH --account=paceship-simpliearn
#SBATCH --qos=embers
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:30:00
#SBATCH --output=logs/graph_serving_%j.out
#SBATCH --error=logs/graph_serving_%j.out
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
export SERVING_MODEL_ID="${SERVING_MODEL_ID:-llama-3.1-8b-instruct}"
export SERVING_REQUIRE_FLASHINFER=1
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
TP=${TP:-1}
export SERVING_TP=$TP
OUT="results/p05_cuda_graph/serving/${GPU}"
[ "$TP" -gt 1 ] && OUT="results/p05_cuda_graph/serving_tp${TP}/${GPU}"
mkdir -p "$OUT" logs
echo "=== job ${SLURM_JOB_ID} node $(hostname) gpu ${GPU} sha $(git rev-parse --short HEAD) tp ${TP} ==="
PORT=7${SLURM_JOB_ID: -3}   # 7000-7999; "97" + 3 digits exceeded 65535 (job 17082202)
export SERVING_STEP_WATCHDOG_S=${SERVING_STEP_WATCHDOG_S:-60}
for ARM in ${ARMS:-eager graphs}; do
    CG=0; [ "$ARM" = graphs ] && CG=1
    SERVING_CUDA_GRAPHS=$CG python3 -m uvicorn serving.server.app:build_default_app --factory \
        --host 127.0.0.1 --port "$PORT" --log-level warning > "logs/server_cg_${ARM}_${SLURM_JOB_ID}.log" 2>&1 &
    PID=$!
    for i in $(seq 1 600); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break; sleep 1; done
    curl -s "http://127.0.0.1:$PORT/health" | python -c "import json,sys; print('capabilities', json.dumps(json.load(sys.stdin)['capabilities']))"
    python3 -m bench.run_p2 --url "http://127.0.0.1:$PORT/v1/chat/completions" --label "$ARM" \
        --results-dir "$OUT" --rates "${RATES:-2,4,8,16,24,32,48}" --duration "${DURATION:-45}" \
        --warmup 10 --drain 15 --prompt-tokens 512 --prompt-unit "${PROMPT_UNIT:-word}" --max-tokens 256 \
        --slo-ttft-ms "${SLO_TTFT_MS:-1000}" --slo-itl-ms "${SLO_ITL_MS:-50}" --seed 20261213 \
        || echo "!!! sweep $ARM failed"
    curl -s "http://127.0.0.1:$PORT/health" > "$OUT/health_${ARM}_${SLURM_JOB_ID}.json"
    kill $PID
    # A TP server that cannot tear down would hang here; cap it (job 17082991).
    for i in $(seq 1 60); do kill -0 $PID 2>/dev/null || break; sleep 1; done
    kill -0 $PID 2>/dev/null && { echo "!!! server $ARM did not exit in 60 s"; kill -9 $PID; pkill -9 -P $PID; }
    wait $PID 2>/dev/null; sleep 5
done
ls -1 "$OUT"
echo "=== graph_serving done ==="
