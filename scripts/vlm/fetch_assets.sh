#!/bin/bash
# Download the model and the images on a cluster LOGIN node, before any job.
# Both downloads resume, because long transfers on the login node are sometimes
# killed partway (cluster instructions, step 4).
#
#   mkdir -p logs
#   setsid nohup bash scripts/vlm/fetch_assets.sh > logs/vlm_fetch.log 2>&1 < /dev/null &
#   tail -f logs/vlm_fetch.log        # ends with FETCH_DONE
#
# The model is Apache 2.0 and not gated, so no Hugging Face token is needed.

set -euo pipefail

STORE="${STORE:-$HOME/ps-simpliearn-0}"
PY="${PY:-$STORE/envs/vlm/bin/python}"
MODEL_ID="${MODEL_ID:-HuggingFaceTB/SmolVLM2-2.2B-Instruct}"
MODEL_REV="${MODEL_REV:-be92141c8d0ceb98596a923c308ac2bbb4a7c466}"
MODEL_DIR="${MODEL_DIR:-$STORE/models/SmolVLM2-2.2B-Instruct}"
COCO_DIR="${COCO_DIR:-$STORE/datasets/coco}"
COCO_URL="http://images.cocodataset.org/zips/val2017.zip"
COCO_BYTES=815585330

export HF_HOME="$STORE/.hf_cache"
mkdir -p "$MODEL_DIR" "$COCO_DIR"

echo "=== model $MODEL_ID @ $MODEL_REV -> $MODEL_DIR"
for attempt in 1 2 3 4 5; do
    if "$PY" - "$MODEL_ID" "$MODEL_REV" "$MODEL_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3],
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "*.md"])
PY
    then break; fi
    echo "model download attempt $attempt failed; retrying in 20 s"; sleep 20
done
du -sh "$MODEL_DIR"
ls -l "$MODEL_DIR"

echo "=== COCO val2017 -> $COCO_DIR"
if [ "$(ls "$COCO_DIR/val2017" 2>/dev/null | wc -l)" -ne 5000 ]; then
    for attempt in 1 2 3 4 5; do
        curl -fL -C - --retry 5 -o "$COCO_DIR/val2017.zip" "$COCO_URL" && break
        echo "COCO download attempt $attempt failed; retrying in 20 s"; sleep 20
    done
    got=$(stat -c %s "$COCO_DIR/val2017.zip")
    [ "$got" -eq "$COCO_BYTES" ] || { echo "val2017.zip is $got bytes, expected $COCO_BYTES"; exit 1; }
    unzip -q -o "$COCO_DIR/val2017.zip" -d "$COCO_DIR"
fi
echo "images: $(ls "$COCO_DIR/val2017" | wc -l)"
echo "FETCH_DONE"
