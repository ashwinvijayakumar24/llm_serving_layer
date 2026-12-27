#!/bin/bash
# Shared body of scripts/vlm/e1.sbatch ... e6.sbatch: run one image-serving
# experiment (bench/run_vlm.py) on the GPU this job was given.
#
# Called by those files with EXP set (E1..E6). Not meant to be submitted itself.
#
#   EXP        experiment name, required
#   ENGINES    "ours", "vllm" or "ours vllm" (default: ours). Engines listed
#              together run back to back in this one job, on the same GPU, which
#              is the only way their numbers may be compared.
#   POINTS     comma-separated point labels, to run a subset
#   RATES      comma-separated request rates, to replace the default rate lists
#   MANIFEST   image list to draw from (default: bench/vlm/manifest_coco.json)
#   BUDGET_S   seconds after which no new point is started (default 3000)
#   FORCE=1    rerun points that already have a complete file
#
# RESUMING. Every point writes results/vlm/<EXP>/<GPU>/<arm>/<point>.json when
# it finishes, and a rerun skips the points that are already there. So a job
# that was stopped, or ran out of its time budget, is continued by submitting
# the same file again. When the budget runs out this script does that itself,
# up to MAX_ATTEMPTS times, unless a file named NO_RESUBMIT exists in the
# experiment's results folder.
set -uo pipefail
: "${EXP:?set EXP to one of E1..E6}"
STORE=${STORE:-$HOME/ps-simpliearn-0}
export HF_HOME=$STORE/.hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
module load cuda/12.9.1
# vLLM's FlashInfer needs `ninja` on PATH (docs/vlm/FINDINGS.md V-015).
export PATH=$PATH:${STORE:-$HOME/ps-simpliearn-0}/envs/vlm-vllm/bin
# Benchmarks never run on the PyTorch fallback backend (plan section 10).
export SERVING_REQUIRE_FLASHINFER=${SERVING_REQUIRE_FLASHINFER:-1}
export FLASHINFER_WORKSPACE_BASE=${STORE:-$HOME/ps-simpliearn-0}/.flashinfer_cache
cd "$SLURM_SUBMIT_DIR"
PY=${PY:-$STORE/envs/vlm/bin/python}
VLLM_PY=${VLLM_PY:-$STORE/envs/vlm-vllm/bin/python}
W=${W:-$STORE/models/SmolVLM2-2.2B-Instruct}
IMAGES=${IMAGES:-$STORE/datasets/coco/val2017}
ENGINES=${ENGINES:-ours}
BUDGET_S=${BUDGET_S:-3000}
ATTEMPT=${ATTEMPT:-1}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-4}
# One port per job: two jobs can share a node, and a server that fails to bind
# must not be mistaken for the other job's (docs/vlm/FINDINGS.md V-029).
PORT=${PORT:-$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 ))}
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
OUT=results/vlm
mkdir -p "$OUT/$EXP/$GPU" logs
echo "=== job $SLURM_JOB_ID qos ${SLURM_JOB_QOS:-?} node $(hostname) gpu $GPU sha $(git rev-parse --short HEAD) exp $EXP engines '$ENGINES' attempt $ATTEMPT ==="
nvidia-smi --query-gpu=name,memory.total --format=csv

# The job's clock started before this script did; SECONDS counts from here, so
# the budget is measured from now and shared by every engine in the job.
FAIL=0
INCOMPLETE=0
for ENGINE in $ENGINES; do
    LEFT=$(( BUDGET_S - SECONDS ))
    if [ "$LEFT" -le 60 ]; then
        echo "--- $ENGINE: no time left in this job"
        INCOMPLETE=1
        continue
    fi
    ARGS=("$EXP" --engine "$ENGINE" --weights "$W" --images "$IMAGES"
          --out "$OUT" --tag "$GPU" --time-budget-s "$LEFT" --port "$PORT")
    [ "$ENGINE" = vllm ] && ARGS+=(--server-python "$VLLM_PY")
    [ -n "${MANIFEST:-}" ] && ARGS+=(--manifest "$MANIFEST")
    [ -n "${POINTS:-}" ] && ARGS+=(--points "$POINTS")
    [ -n "${RATES:-}" ] && ARGS+=(--rates "$RATES")
    [ "${FORCE:-0}" = 1 ] && ARGS+=(--force)
    echo; echo ">>> $PY bench/run_vlm.py ${ARGS[*]}"
    "$PY" bench/run_vlm.py "${ARGS[@]}"
    RC=$?
    case $RC in
        0) ;;
        3) echo "--- $ENGINE: time budget reached, points remain"; INCOMPLETE=1 ;;
        *) echo "!!! FAILED ($RC): $EXP $ENGINE"; FAIL=1 ;;
    esac
done

if [ "$INCOMPLETE" = 1 ] && [ "$FAIL" = 0 ]; then
    if [ -e "$OUT/$EXP/NO_RESUBMIT" ]; then
        echo "=== points remain; NO_RESUBMIT is present, not resubmitting ==="
    elif [ "$ATTEMPT" -ge "$MAX_ATTEMPTS" ]; then
        echo "=== points remain after $ATTEMPT attempts; resubmit by hand ==="
        FAIL=1
    else
        SELF=scripts/vlm/$(echo "$EXP" | tr 'A-Z' 'a-z').sbatch
        echo "=== points remain; resubmitting $SELF (attempt $((ATTEMPT + 1))) ==="
        sbatch --export=ALL,ATTEMPT=$((ATTEMPT + 1)) "$SELF" || FAIL=1
    fi
fi
echo "=== vlm $EXP done FAIL=$FAIL INCOMPLETE=$INCOMPLETE ==="
echo JOB_DONE
exit $FAIL
