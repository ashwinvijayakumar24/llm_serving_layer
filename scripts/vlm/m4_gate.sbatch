#!/bin/bash
# M4: gate G3, the full HTTP server on the 20 gate pairs across prefill chunk
# sizes 64, 512 and whole prompt, batching, both caches on and off, lazy mode,
# the tile cap and forced preemption. In every configuration each request must
# be identical to the baseline or first differ at a near-tie the gate measures
# itself (FINDINGS V-021); the baseline must equal gate G2's; a preemption and
# a lazy skip must actually happen.
# Artifacts: results/vlm/m4/<GPU>/g3_gate.json and one server log per configuration.
# Needs results/vlm/m3/<GPU>/g2_gate.json. POSITION_IDS must be the G2 variant
# that passed.
#
#   mkdir -p logs && sbatch scripts/vlm/m4_gate.sbatch
#   POSITION_IDS=hf_fp16 sbatch --export=ALL scripts/vlm/m4_gate.sbatch   # the other G2 variant
#SBATCH --job-name=vlm_m4_gate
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
# FlashInfer compiles its kernels on first use and needs `ninja` on PATH
# (docs/vlm/FINDINGS.md V-015). SERVING_REQUIRE_FLASHINFER=1 makes the server
# refuse to fall back to the PyTorch backend.
export PATH=$PATH:$STORE/envs/vlm/bin
export FLASHINFER_WORKSPACE_BASE=$STORE/.flashinfer_cache
cd "$SLURM_SUBMIT_DIR"
PY=$STORE/envs/vlm/bin/python
W=${W:-$STORE/models/SmolVLM2-2.2B-Instruct}
IMAGES=${IMAGES:-$STORE/datasets/coco/val2017}
STASH=${STASH:-$STORE/vlm_scratch/ref_inputs}
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
OUT=${OUT:-results/vlm/m4/$GPU}
REF=${REF:-results/vlm/m0/$GPU}
mkdir -p "$OUT" logs
echo "=== job $SLURM_JOB_ID qos ${SLURM_JOB_QOS:-?} node $(hostname) gpu $GPU sha $(git rev-parse --short HEAD) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv
FAIL=0
run() { echo; echo ">>> $*"; "$@" || { echo "!!! FAILED ($?): $*"; FAIL=1; }; }
need() { [ -e "$1" ] || { echo "!!! missing $1: $2"; FAIL=1; }; }

G2=${G2:-results/vlm/m3/$GPU/g2_gate.json}
need "$G2" "run scripts/vlm/m3_gate.sbatch first"
G2_ARGS=()
[ -e "$G2" ] && G2_ARGS=(--g2 "$G2")
REF_ARGS=()
[ -e "$REF/reference_fp16.json" ] && REF_ARGS=(--reference "$REF/reference_fp16.json")
[ -e "$REF/reference_fp32.json" ] && REF_ARGS+=(--reference-fp32 "$REF/reference_fp32.json")
run "$PY" scripts/vlm/g3_gate.py --weights "$W" --images "$IMAGES" \
    --position-ids "${POSITION_IDS:-arange}" ${G2_ARGS[@]+"${G2_ARGS[@]}"} ${REF_ARGS[@]+"${REF_ARGS[@]}"} \
    --g2-rule "${G2_RULE:-strict}" --port "${PORT:-8077}" --out "$OUT"
echo "=== vlm_m4_gate done FAIL=$FAIL ==="
echo JOB_DONE
exit $FAIL
