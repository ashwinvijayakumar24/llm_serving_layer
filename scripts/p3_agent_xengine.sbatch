#!/bin/bash
# Phase 3 reference arms: the SAME agent trace (bench/run_agent.py, same seed)
# against vLLM and SGLang, with the KV pool capped to the 65,536 tokens our
# p3_agent_bench.sbatch runs use, so memory pressure binds at the same point.
# The other engines get no session hints: prefix caching is their only lever.
# This is the reference the plan asks for in §6.3.
#   sbatch scripts/p3_agent_xengine.sbatch
#   ENGINES="vllm" REGIMES="medium" AGENTS="24" sbatch scripts/p3_agent_xengine.sbatch
#SBATCH --job-name=p3_agent_xe
#SBATCH --account=paceship-simpliearn
#SBATCH --qos=embers
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=03:00:00
#SBATCH --output=logs/p3_agent_xe_%j.out
#SBATCH --error=logs/p3_agent_xe_%j.out
set -u
module load cuda/12.9.1
module load anaconda3
conda activate llm
cd "${SLURM_SUBMIT_DIR}"
source scripts/gpu_preflight.sh
gpu_preflight || { echo "=== aborting: allocated GPU is not empty ==="; exit 3; }
export HF_HUB_OFFLINE=1
export PYTHONPATH="${SLURM_SUBMIT_DIR}:${PYTHONPATH:-}"
WEIGHTS="${LLM_WEIGHTS_PATH:-$HOME/ps-simpliearn-0/weights/Llama-3.1-8B-Instruct}"
ENV_ROOT="${ENV_ROOT:-$HOME/ps-simpliearn-0/xengine_envs}"
VLLM_PY="${VLLM_PY:-$ENV_ROOT/xengine-vllm/bin/python}"
SGLANG_PY="${SGLANG_PY:-$ENV_ROOT/xengine-sglang/bin/python}"
NAME=llama-3.1-8b-instruct
KV_BLOCKS="${KV_BLOCKS:-4096}"                 # x16 = 65,536 tokens, as in p3_agent_bench
KV_TOKENS=$((KV_BLOCKS * 16))
ENGINES="${ENGINES:-vllm sglang}"
REGIMES="${REGIMES:-fast medium slow}"
AGENTS="${AGENTS:-8 24}"
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
OUT="results/p3_agent/${GPU}/xengine"
mkdir -p "$OUT" logs
PORT=6${SLURM_JOB_ID: -3}
echo "=== job ${SLURM_JOB_ID} node $(hostname) gpu ${GPU} sha $(git rev-parse --short HEAD) kv_tokens ${KV_TOKENS} ==="
for ENG in $ENGINES; do
    case $ENG in
        vllm)
            "$VLLM_PY" -c 'import vllm; print("vllm", vllm.__version__)'
            "$VLLM_PY" -m vllm.entrypoints.cli.main serve "$WEIGHTS" \
                --served-model-name "$NAME" --host 127.0.0.1 --port "$PORT" \
                --dtype bfloat16 --seed 0 --max-model-len 16384 \
                --block-size 16 --num-gpu-blocks-override "$KV_BLOCKS" \
                > "logs/p3xe_server_${ENG}_${SLURM_JOB_ID}.log" 2>&1 & ;;
        sglang)
            "$SGLANG_PY" -c 'import sglang; print("sglang", sglang.__version__)'
            "$SGLANG_PY" -m sglang.launch_server --model-path "$WEIGHTS" \
                --served-model-name "$NAME" --host 127.0.0.1 --port "$PORT" \
                --dtype bfloat16 --random-seed 0 --context-length 16384 \
                --max-total-tokens "$KV_TOKENS" --enable-metrics \
                > "logs/p3xe_server_${ENG}_${SLURM_JOB_ID}.log" 2>&1 & ;;
        *) echo "unknown engine $ENG"; continue ;;
    esac
    PID=$!
    UP=0
    for i in $(seq 1 900); do
        curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && { UP=1; break; }
        kill -0 $PID 2>/dev/null || break
        sleep 1
    done
    if [ "$UP" != 1 ]; then
        echo "!!! $ENG did not come up"; tail -30 "logs/p3xe_server_${ENG}_${SLURM_JOB_ID}.log"
        kill $PID 2>/dev/null; wait $PID 2>/dev/null; continue
    fi
    echo "--- engine $ENG ---"
    for R in $REGIMES; do
        DUR=150; [ "$R" = slow ] && DUR=240
        for N in $AGENTS; do
            python3 -m bench.run_agent --url "http://127.0.0.1:$PORT" --label "$ENG${SEED:+_s$SEED}" \
                --seed "${SEED:-20261213}" --model "$NAME" --no-session-hints \
                --regime "$R" --agents "$N" --duration "$DUR" --warmup 20 --out "$OUT" \
                || echo "!!! $ENG $R $N failed"
        done
    done
    curl -s "http://127.0.0.1:$PORT/metrics" > "$OUT/metrics_${ENG}_${SLURM_JOB_ID}.txt" || true
    kill $PID; wait $PID 2>/dev/null; sleep 10
done
ls "$OUT" | wc -l
echo "=== p3_agent_xengine done ==="
