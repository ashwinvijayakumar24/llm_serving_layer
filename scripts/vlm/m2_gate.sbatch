#!/bin/bash
# M2: gate G1, our vision encoder and connector against Hugging Face on the
# exact pixel tensors the M0 reference saw.
# Artifacts: results/vlm/m2/<GPU>/g1_encoder.json.
# Needs the stash written by scripts/vlm/m0_reference.sbatch.
#
#   mkdir -p logs && sbatch scripts/vlm/m2_gate.sbatch
#SBATCH --job-name=vlm_m2_gate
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
OUT=results/vlm/m2/$GPU
REF=${REF:-results/vlm/m0/$GPU}
mkdir -p "$OUT" logs
echo "=== job $SLURM_JOB_ID qos ${SLURM_JOB_QOS:-?} node $(hostname) gpu $GPU sha $(git rev-parse --short HEAD) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv
FAIL=0
run() { echo; echo ">>> $*"; "$@" || { echo "!!! FAILED ($?): $*"; FAIL=1; }; }
need() { [ -e "$1" ] || { echo "!!! missing $1: $2"; FAIL=1; }; }

need "$STASH" "run scripts/vlm/m0_reference.sbatch first (it writes the stashed inputs)"
run "$PY" scripts/vlm/g1_encoder_gate.py --weights "$W" --stash "$STASH" \
    --out "$OUT/g1_encoder.json"
echo "=== vlm_m2_gate done FAIL=$FAIL ==="
echo JOB_DONE
exit $FAIL
