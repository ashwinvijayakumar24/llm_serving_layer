#!/bin/bash
# M5: the image cache on real weights. Plan tests 7, 8, 10 and 12 (and forced
# preemption) in tests/test_mm_gpu.py, then the CPU image suites on the same
# node as a record that the two agree.
# Artifacts: results/vlm/m5/<GPU>/test_mm_gpu.log and junit XML files.
#
#   mkdir -p logs && sbatch scripts/vlm/m5_gate.sbatch
#SBATCH --job-name=vlm_m5_gate
#SBATCH --account=paceship-simpliearn
#SBATCH --qos=embers
#SBATCH --partition=gpu-l40s
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
STORE=$HOME/ps-simpliearn-0
export HF_HOME=$STORE/.hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
module load cuda/12.9.1
cd "$SLURM_SUBMIT_DIR"
PY=$STORE/envs/vlm/bin/python
W=${W:-$STORE/models/SmolVLM2-2.2B-Instruct}
IMAGES=${IMAGES:-$STORE/datasets/coco/val2017}
STASH=${STASH:-$STORE/vlm_scratch/ref_inputs}
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
OUT=${OUT:-results/vlm/m5/$GPU}
REF=${REF:-results/vlm/m0/$GPU}
mkdir -p "$OUT" logs
echo "=== job $SLURM_JOB_ID qos ${SLURM_JOB_QOS:-?} node $(hostname) gpu $GPU sha $(git rev-parse --short HEAD) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv
FAIL=0
run() { echo; echo ">>> $*"; "$@" || { echo "!!! FAILED ($?): $*"; FAIL=1; }; }
need() { [ -e "$1" ] || { echo "!!! missing $1: $2"; FAIL=1; }; }

export REQUIRE_GPU=1 SMOLVLM_WEIGHTS_PATH="$W" SMOLVLM_PROCESSOR_DIR="$W"
set -o pipefail
run "$PY" -m pytest tests/test_mm_gpu.py -v -s -p no:cacheprovider \
    --junitxml "$OUT/test_mm_gpu.xml" 2>&1 | tee "$OUT/test_mm_gpu.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || FAIL=1
run "$PY" -m pytest tests/test_mm_cache.py tests/test_mm_scheduler.py tests/test_mm_isolation.py \
    tests/test_mm_server.py tests/test_mm_prompt.py -q -p no:cacheprovider \
    --junitxml "$OUT/test_mm_cpu.xml"
echo "=== vlm_m5_gate done FAIL=$FAIL ==="
echo JOB_DONE
exit $FAIL
