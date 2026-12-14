#!/bin/bash
# Fit the mock replica's prefill coefficient to the real 1B replica on H200 (the
# configuration the mock's decode defaults came from: Llama 3.2 1B, CUDA-graph
# decode), then run the mock with the fitted value and record the gap.
# Output: results/p2_fleet/mock_fit/.
#   sbatch scripts/fit_mock.sbatch
#SBATCH --job-name=fit_mock
#SBATCH --account=paceship-simpliearn
#SBATCH --qos=embers
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=logs/fit_mock_%j.out
#SBATCH --error=logs/fit_mock_%j.out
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
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
OUT="results/p2_fleet/mock_fit/${GPU}"
mkdir -p "$OUT" logs
PORT=5${SLURM_JOB_ID: -3}; MPORT=$((PORT + 1))
echo "=== job ${SLURM_JOB_ID} node $(hostname) gpu ${GPU} sha $(git rev-parse --short HEAD) ==="

SERVING_CUDA_GRAPHS=${CUDA_GRAPHS:-1} python3 -m uvicorn serving.server.app:build_default_app --factory \
    --host 127.0.0.1 --port "$PORT" --log-level warning > "logs/fit_mock_real_${SLURM_JOB_ID}.log" 2>&1 &
PID=$!
for i in $(seq 1 600); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break; sleep 1; done
python3 scripts/fit_mock.py measure --url "http://127.0.0.1:$PORT" --label real \
    --out "$OUT/real_${SLURM_JOB_ID}.json" || { echo "!!! real measure failed"; kill $PID; exit 1; }
kill $PID; wait $PID 2>/dev/null
python3 scripts/fit_mock.py fit "$OUT/real_${SLURM_JOB_ID}.json" | tee "$OUT/fit_${SLURM_JOB_ID}.json"
B=$(python3 -c "import json; print(json.load(open('$OUT/fit_${SLURM_JOB_ID}.json'))['prefill_ms_per_token'])")

MOCK_PREFILL_MS_PER_TOKEN=$B python3 -m serving.fleet.mock_replica --port "$MPORT" \
    > "logs/fit_mock_mock_${SLURM_JOB_ID}.log" 2>&1 &
MPID=$!
for i in $(seq 1 60); do curl -sf "http://127.0.0.1:$MPORT/health" >/dev/null 2>&1 && break; sleep 1; done
python3 scripts/fit_mock.py measure --url "http://127.0.0.1:$MPORT" --label mock_fitted \
    --out "$OUT/mock_${SLURM_JOB_ID}.json"
kill $MPID; wait $MPID 2>/dev/null
python3 scripts/fit_mock.py compare "$OUT/real_${SLURM_JOB_ID}.json" "$OUT/mock_${SLURM_JOB_ID}.json" \
    --out "$OUT/compare_${SLURM_JOB_ID}.json" | tail -40
echo "=== fit_mock done ==="
