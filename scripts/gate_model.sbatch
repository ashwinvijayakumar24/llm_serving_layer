#!/bin/bash
# Phase 0.3 / 1A model gate: engine parity (1B), HF parity (1B, 3B, 8B),
# and tensor parallelism tp=1/2/4 on 8B. Artifacts: results/p03_model/, results/p1a_tp/.
#
#   sbatch --partition=gpu-h200 --gres=gpu:h200:4 scripts/gate_model.sbatch
#   sbatch --partition=gpu-l40s --gres=gpu:l40s:4 --cpus-per-task=16 scripts/gate_model.sbatch
#SBATCH --job-name=gate_model
#SBATCH --account=paceship-simpliearn
#SBATCH --qos=embers
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:h200:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=02:00:00
#SBATCH --output=logs/gate_model_%j.out
#SBATCH --error=logs/gate_model_%j.out
set -u
module load cuda/12.9.1
module load anaconda3
conda activate llm
cd "${SLURM_SUBMIT_DIR}"
export HF_HUB_OFFLINE=1
export PYTHONPATH="${SLURM_SUBMIT_DIR}:${SLURM_SUBMIT_DIR}/vendor/llm_inference_engine:${PYTHONPATH:-}"
W1B="$HOME/ps-simpliearn-0/llm_inference_engine/weights"
W3B="$HOME/ps-simpliearn-0/weights/Llama-3.2-3B-Instruct"
W8B="$HOME/ps-simpliearn-0/weights/Llama-3.1-8B-Instruct"
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
P03="results/p03_model/${GPU}"; P1A="results/p1a_tp/${GPU}"
mkdir -p "$P03" "$P1A" logs
nvidia-smi topo -m | tee "$P1A/topo_${SLURM_JOB_ID}.txt"
echo "=== job ${SLURM_JOB_ID} node $(hostname) gpu ${GPU} sha $(git rev-parse --short HEAD) ==="
# A checkpoint counts only if every shard the index names is present and no
# download is still in flight (snapshot_download stages *.incomplete files).
complete() {
    python - "$1" <<'PY'
import json, pathlib, sys
r = pathlib.Path(sys.argv[1])
idx = r / "model.safetensors.index.json"
names = set(json.loads(idx.read_text())["weight_map"].values()) if idx.exists() else {"model.safetensors"}
ok = (r / "config.json").exists() and all((r / n).exists() for n in names) \
     and not list(r.rglob("*.incomplete"))
sys.exit(0 if ok else 1)
PY
}
FAIL=0
run() { echo; echo ">>> $*"; "$@" || { echo "!!! FAILED: $*"; FAIL=1; }; }

run python scripts/gate_model.py --weights "$W1B" --mode engine-parity --out "$P03"
for W in "$W1B" "$W3B" "$W8B"; do
    complete "$W" || { echo "skip $W (weights incomplete)"; continue; }
    run python scripts/gate_model.py --weights "$W" --mode hf-parity --out "$P03"
done
for W in "$W8B" "$W3B"; do
    complete "$W" || continue
    for TP in 1 2 4; do
        run torchrun --standalone --nproc-per-node "$TP" scripts/gate_model.py \
            --weights "$W" --mode tp --out "$P1A"
    done
done
echo "=== gate_model done FAIL=${FAIL} ==="
exit $FAIL
