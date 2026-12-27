#!/bin/bash
# Build the two Python environments the vision work needs on the cluster.
#
#   vlm        our server, the Hugging Face reference, the test suite
#   vlm-vllm   the vLLM server only (it pins its own torch)
#
# Two environments for the reason scripts/xengine/setup_envs.sh gives: vLLM pins
# an exact torch build, and installing it next to our own stack would let pip
# replace the torch our numbers were measured on.
#
# The `vlm` environment pins transformers INSIDE the window vLLM 0.31.0 accepts
# (>=5.10.4,<5.18), so the Hugging Face reference and the vLLM arm run the same
# image-processor code. torchvision is required: transformers 5.x refuses to
# construct the SmolVLM image processor without it (docs/vlm/FINDINGS.md V-004).
#
# Run on a cluster LOGIN node (it only downloads and installs):
#   bash scripts/vlm/setup_env.sh            # both
#   bash scripts/vlm/setup_env.sh vlm        # one
#
# Never rerun this while a job is using the environment (cluster instructions, rule 6).

set -euo pipefail

STORE="${STORE:-$HOME/ps-simpliearn-0}"
ENV_ROOT="${ENV_ROOT:-$STORE/envs}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
TORCH_VERSION="${TORCH_VERSION:-2.13.0}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.28.0}"
TRANSFORMERS_SPEC="${TRANSFORMERS_SPEC:-transformers>=5.10.4,<5.18}"
VLLM_VERSION="${VLLM_VERSION:-0.31.0}"
OUT="${OUT:-results/vlm/_env}"

# pip and the Hugging Face cache default to the 20 GB home folder.
export PIP_CACHE_DIR="$STORE/.pip_cache"
export HF_HOME="$STORE/.hf_cache"

TARGETS=("$@")
[ ${#TARGETS[@]} -eq 0 ] && TARGETS=(vlm vlm-vllm)
mkdir -p "$ENV_ROOT" "$OUT" "$PIP_CACHE_DIR"

make_env () {
    local prefix=$1
    if [ ! -x "$prefix/bin/python" ]; then
        conda create -y -q -p "$prefix" "python=${PYTHON_VERSION}" >&2
    fi
    "$prefix/bin/python" -m pip install -q --upgrade pip >&2
    echo "$prefix/bin/python"
}

record () {   # $1 = env name, $2 = python
    {
        echo "=== $1  ($(date -u +%Y-%m-%dT%H:%M:%SZ))  python: $2"
        "$2" - <<'PY'
import importlib, platform
print("python", platform.python_version())
for mod in ("torch", "torchvision", "transformers", "tokenizers", "safetensors", "PIL",
            "num2words", "vllm", "flashinfer", "fastapi"):
    try:
        print(mod, getattr(importlib.import_module(mod), "__version__", "?"))
    except Exception as e:  # noqa: BLE001 - record any import failure verbatim
        print(mod, f"(not importable: {type(e).__name__}: {e})"[:200])
try:
    import torch
    print("torch.version.cuda", torch.version.cuda)
except Exception:
    pass
PY
        echo
    } | tee -a "$OUT/versions.txt"
    "$2" -m pip freeze > "$OUT/pip_freeze_$1.txt"
}

for t in "${TARGETS[@]}"; do
    case "$t" in
        vlm)
            py=$(make_env "$ENV_ROOT/vlm")
            "$py" -m pip install "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" \
                "$TRANSFORMERS_SPEC" "tokenizers>=0.21.1" safetensors pillow num2words \
                huggingface_hub 2>&1 | tee "$OUT/pip_install_vlm.log"
            # The repo's own dependencies (server, tests, benchmarks). The engine
            # submodule and FlashInfer are added in M1, where they are first used.
            "$py" -m pip install -e ".[dev,bench]" 2>&1 | tee -a "$OUT/pip_install_vlm.log"
            record vlm "$py"
            ;;
        vlm-vllm)
            py=$(make_env "$ENV_ROOT/vlm-vllm")
            "$py" -m pip install "vllm==${VLLM_VERSION}" pillow num2words 2>&1 \
                | tee "$OUT/pip_install_vlm-vllm.log"
            record vlm-vllm "$py"
            ;;
        *) echo "unknown target: $t (expected vlm or vlm-vllm)"; exit 2 ;;
    esac
done
echo "SETUP_DONE"
