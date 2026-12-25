#!/bin/bash
# M0: the Hugging Face reference for SmolVLM2 in three number formats, the
# processor check, and the image manifest. Artifacts: results/vlm/m0/<GPU>/.
#
#   mkdir -p logs && sbatch scripts/vlm/m0_reference.sbatch
#   sbatch --partition=gpu-a100 --gres=gpu:a100:1 --cpus-per-task=8 scripts/vlm/m0_reference.sbatch
#SBATCH --job-name=vlm_m0_ref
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
OUT=results/vlm/m0/$GPU
mkdir -p "$OUT" logs
echo "=== job $SLURM_JOB_ID qos ${SLURM_JOB_QOS:-?} node $(hostname) gpu $GPU sha $(git rev-parse --short HEAD) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv
FAIL=0
run() { echo; echo ">>> $*"; "$@" || { echo "!!! FAILED ($?): $*"; FAIL=1; }; }

[ -f bench/vlm/gate_pairs.json ] || run "$PY" scripts/vlm/make_manifest.py --images "$IMAGES" --out bench/vlm
run "$PY" scripts/vlm/hf_reference.py --weights "$W" --processor-only --out "$OUT"
for D in fp32 fp16 bf16; do
    run "$PY" scripts/vlm/hf_reference.py --weights "$W" --images "$IMAGES" --dtype "$D" \
        --out "$OUT" --stash "$STASH"
done
run "$PY" scripts/vlm/hf_reference.py --summarize --out "$OUT"
echo "=== vlm_m0_ref done FAIL=$FAIL ==="
echo JOB_DONE
exit $FAIL
