#!/bin/bash
# M1: the text path of SmolVLM2 through our loader and paged attention, against
# Hugging Face, in fp16 (the gate) and fp32 and bf16 (context).
# Artifacts: results/vlm/m1/<GPU>/m1_text_gate_<dtype>.json.
#
#   mkdir -p logs && sbatch scripts/vlm/m1_gate.sbatch
#SBATCH --job-name=vlm_m1_gate
#SBATCH --account=paceship-simpliearn
#SBATCH --qos=embers
#SBATCH --partition=gpu-l40s
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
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
OUT=results/vlm/m1/$GPU
REF=${REF:-results/vlm/m0/$GPU}
mkdir -p "$OUT" logs
echo "=== job $SLURM_JOB_ID qos ${SLURM_JOB_QOS:-?} node $(hostname) gpu $GPU sha $(git rev-parse --short HEAD) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv
FAIL=0
run() { echo; echo ">>> $*"; "$@" || { echo "!!! FAILED ($?): $*"; FAIL=1; }; }
need() { [ -e "$1" ] || { echo "!!! missing $1: $2"; FAIL=1; }; }

for D in fp16 fp32 bf16; do
    run "$PY" scripts/vlm/m1_text_gate.py --weights "$W" --dtype "$D" --out "$OUT"
done
run "$PY" -m pytest tests/test_model_profile.py -q -p no:cacheprovider
echo "=== vlm_m1_gate done FAIL=$FAIL ==="
echo JOB_DONE
exit $FAIL
