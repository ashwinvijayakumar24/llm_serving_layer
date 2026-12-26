#!/bin/bash
# M3: gate G2, our fp16 stack (encoder, virtual ids, embedding override, paged
# attention) against the Hugging Face fp16 reference, on 20 image and prompt
# pairs. Our encoder is run with both position-id variants (FINDINGS V-011);
# PASS_ON picks the one that decides the exit status.
# Artifacts: results/vlm/m3/<GPU>/g2_gate.json.
# Needs results/vlm/m0/<GPU>/reference_fp16.json and reference_fp32.json, and the stash.
#
#   mkdir -p logs && sbatch scripts/vlm/m3_gate.sbatch
#   PASS_ON=arange sbatch --export=ALL scripts/vlm/m3_gate.sbatch
#SBATCH --job-name=vlm_m3_gate
#SBATCH --account=paceship-simpliearn
#SBATCH --qos=embers
#SBATCH --partition=gpu-l40s
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:45:00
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
OUT=results/vlm/m3/$GPU
REF=${REF:-results/vlm/m0/$GPU}
mkdir -p "$OUT" logs
echo "=== job $SLURM_JOB_ID qos ${SLURM_JOB_QOS:-?} node $(hostname) gpu $GPU sha $(git rev-parse --short HEAD) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv
FAIL=0
run() { echo; echo ">>> $*"; "$@" || { echo "!!! FAILED ($?): $*"; FAIL=1; }; }
need() { [ -e "$1" ] || { echo "!!! missing $1: $2"; FAIL=1; }; }

need "$REF/reference_fp16.json" "run scripts/vlm/m0_reference.sbatch first"
need "$STASH" "run scripts/vlm/m0_reference.sbatch first (it writes the stashed inputs)"
run "$PY" scripts/vlm/g2_gate.py --weights "$W" --stash "$STASH" \
    --reference "$REF/reference_fp16.json" --reference-fp32 "$REF/reference_fp32.json" \
    --hf-teacher-force --pass-on "${PASS_ON:-hf_fp16}" --out "$OUT/g2_gate.json"
echo "=== vlm_m3_gate done FAIL=$FAIL ==="
echo JOB_DONE
exit $FAIL
