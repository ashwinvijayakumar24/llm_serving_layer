#!/bin/bash
# Phase 1B benchmark: two GPUs, three arms, same open-loop sweep, SLO fixed.
#   colocated  two ordinary replicas behind the least-outstanding router
#   pd_ipc     1 prefill + 1 decode replica, KV over CUDA IPC (device-to-device)
#   pd_host    1 prefill + 1 decode replica, KV staged through host memory
# Prompt-heavy by default (2048 in / 128 out), where P/D is supposed to help:
# long prefills no longer stall the decode batch.
#   sbatch --partition=gpu-h200 --gres=gpu:h200:2 --cpus-per-task=16 scripts/pd_bench.sbatch
#   sbatch --partition=gpu-l40s --gres=gpu:l40s:2 scripts/pd_bench.sbatch
#SBATCH --job-name=pd_bench
#SBATCH --account=paceship-simpliearn
#SBATCH --qos=embers
#SBATCH --partition=gpu-l40s
#SBATCH --gres=gpu:l40s:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=180G
#SBATCH --time=03:00:00
#SBATCH --output=logs/pd_bench_%j.out
#SBATCH --error=logs/pd_bench_%j.out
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
export CUDA_VISIBLE_DEVICES=0,1
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
OUT="results/p1b_pd/${GPU}"
mkdir -p "$OUT" logs
nvidia-smi topo -m | tee "$OUT/topo_${SLURM_JOB_ID}.txt"
echo "=== job ${SLURM_JOB_ID} node $(hostname) gpu ${GPU} sha $(git rev-parse --short HEAD) ==="
B=${SLURM_JOB_ID: -2}
# Ports must stay <= 65535: "95${B}1" was 95391 for job 17120439 and 95581
# for 17081958, so no replica could ever bind and the health wait timed out.
R0=7${B}1; R1=7${B}2; FRONT=7${B}3
PIDS=()
start () {   # $1=name $2=port $3..=env
    local name=$1 port=$2; shift 2
    env "$@" python3 -m uvicorn "${APP:-serving.server.app:build_default_app}" --factory \
        --host 127.0.0.1 --port "$port" --log-level warning \
        > "logs/pd_${name}_${SLURM_JOB_ID}.log" 2>&1 &
    PIDS+=($!)
    for i in $(seq 1 ${HEALTH_TIMEOUT_S:-900}); do
        curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1 && { echo "  $name up :$port (${i}s)"; return 0; }
        sleep 1
    done
    # Where is it stuck? The server dumps all thread stacks on SIGUSR1.
    kill -USR1 "${PIDS[-1]}" 2>/dev/null; sleep 3
    echo "FATAL: $name not healthy"; tail -60 "logs/pd_${name}_${SLURM_JOB_ID}.log"; return 1
}
stop_all () {
    for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null; done
    sleep 10
    for p in "${PIDS[@]:-}"; do kill -9 "$p" 2>/dev/null; done
    wait 2>/dev/null; PIDS=(); sleep 5
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
}
trap stop_all EXIT
sweep () {   # $1=label
    python3 -m bench.run_p2 --url "http://127.0.0.1:${FRONT}/v1/chat/completions" --label "$1" \
        --results-dir "$OUT" --rates "${RATES:-0.5,1,2,3,4,6}" --duration "${DURATION:-60}" \
        --warmup 15 --drain 15 --prompt-tokens "${PROMPT_TOKENS:-2048}" \
        --prompt-unit "${PROMPT_UNIT:-token}" \
        --max-tokens "${MAX_TOKENS:-128}" --slo-ttft-ms "${SLO_TTFT_MS:-2000}" \
        --slo-itl-ms "${SLO_ITL_MS:-150}" --seed 20261213 || echo "!!! sweep $1 failed"
}
snap () {    # $1=label $2..=urls
    local label=$1; shift
    for u in "$@"; do curl -s "$u/health" > "$OUT/health_${label}_$(echo "$u" | tr -dc 0-9)_${SLURM_JOB_ID}.json"; done
}

for ARM in ${ARMS:-colocated pd_ipc pd_host}; do
    echo; echo "############ ${ARM} ############"
    if [ "$ARM" = colocated ]; then
        start r0 $R0 SERVING_DEVICE=cuda:0 || { stop_all; continue; }
        start r1 $R1 SERVING_DEVICE=cuda:1 || { stop_all; continue; }
        APP=scripts._router_entry:app start router $FRONT ROUTER_POLICY=least_outstanding \
            ROUTER_REPLICAS="http://127.0.0.1:$R0,http://127.0.0.1:$R1" || { stop_all; continue; }
    else
        T=cuda_ipc; [ "$ARM" = pd_host ] && T=host
        start prefill $R0 SERVING_DEVICE=cuda:0 SERVING_EXTRA_HEADROOM_GB=${PREFILL_HEADROOM_GB:-6} || { stop_all; continue; }
        start decode $R1 SERVING_DEVICE=cuda:1 || { stop_all; continue; }
        APP=serving.pd.proxy:build_pd_proxy start proxy $FRONT PD_TRANSPORT=$T \
            PD_PREFILL_URLS="http://127.0.0.1:$R0" PD_DECODE_URLS="http://127.0.0.1:$R1" \
            || { stop_all; continue; }
    fi
    sweep "$ARM"
    snap "$ARM" "http://127.0.0.1:$R0" "http://127.0.0.1:$R1" "http://127.0.0.1:$FRONT"
    stop_all
done
ls -1 "$OUT" | tail -40
echo "=== pd_bench done ==="
