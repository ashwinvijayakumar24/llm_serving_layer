"""
Build the fixed image list the vision experiments use, and the 20 image and
prompt pairs the correctness gates use.

WHY A COMMITTED LIST AND NOT THE IMAGES
---------------------------------------
About 70% of COCO val2017 photos carry non-commercial Flickr licences, so the
pixels never enter this repository. What is committed is the file name, the
size, and a SHA-256 of each file: enough to rebuild the exact workload from a
fresh download and to detect a different or corrupted copy.

WHY THE GATE PAIRS ARE CHOSEN BY GRID SHAPE
-------------------------------------------
Token cost depends on aspect ratio (serving/multimodal/tiles.py). A gate that
only used 4:3 landscape photos would never exercise the portrait layout (4 rows
of 3) or the square one (4 by 4), and a row/column mix-up would pass it.

    python scripts/vlm/make_manifest.py --images $COCO/val2017 --out bench/vlm

A LARGER LIST FOR LONG RUNS
---------------------------
A 150-second window at 12 requests per second with no repeats needs about 2,100
distinct images, more than the 1,000 above (docs/vlm/FINDINGS.md V-032). `--all`
writes manifest_coco_all.json with every image and leaves the two files above
untouched, so the gate pairs and the earlier runs keep their exact inputs.

    python scripts/vlm/make_manifest.py --images $COCO/val2017 --out bench/vlm --all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1].parent
sys.path[:0] = [str(ROOT)]

from serving.multimodal.tiles import tile_grid  # noqa: E402

SEED = 20261225
N_MANIFEST = 1000

QUESTIONS = [
    "Can you describe this image?",
    "What is the main object in this picture?",
    "How many people are in this image?",
    "What colors stand out in this photo?",
    "Where was this picture most likely taken?",
]
# (rows, cols) -> how many of the 20 pairs. Falls back to 3x4 when COCO has too
# few of a shape.
GATE_SHAPES = [((3, 4), 8), ((4, 3), 5), ((4, 4), 5), ((2, 4), 1), ((4, 2), 1)]


def main() -> int:
    from PIL import Image

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default=str(ROOT / "bench" / "vlm"))
    ap.add_argument("--all", action="store_true",
                    help="write manifest_coco_all.json with every image; no gate pairs")
    args = ap.parse_args()

    files = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() == ".jpg")
    if not files:
        print(f"no .jpg files under {args.images}")
        return 1
    rng = random.Random(SEED)
    chosen = files if args.all else sorted(rng.sample(files, min(N_MANIFEST, len(files))))

    entries = []
    for p in chosen:
        with Image.open(p) as im:
            w, h = im.size
        g = tile_grid(h, w)
        data = p.read_bytes()
        entries.append({"file_name": p.name, "width": w, "height": h, "bytes": len(data),
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "grid": [g.rows, g.cols], "image_tokens": g.image_tokens})

    shapes = Counter(tuple(e["grid"]) for e in entries)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = "manifest_coco_all.json" if args.all else "manifest_coco.json"
    (out / name).write_text(json.dumps({
        "source": "COCO val2017 (http://images.cocodataset.org/zips/val2017.zip)",
        "seed": SEED, "n_source_files": len(files), "n": len(entries),
        "grid_counts": {f"{r}x{c}": n for (r, c), n in sorted(shapes.items())},
        "image_tokens_counts": dict(sorted(Counter(e["image_tokens"] for e in entries).items())),
        "images": entries}, indent=1))
    if args.all:
        print(f"{name}: {len(entries)} images")
        return 0

    by_shape: dict[tuple[int, int], list[dict]] = {}
    for e in entries:
        by_shape.setdefault(tuple(e["grid"]), []).append(e)
    picked, used, short = [], set(), 0
    for shape, want in GATE_SHAPES:
        pool = by_shape.get(shape, [])[:want]
        short += want - len(pool)
        picked += pool
        used |= {e["file_name"] for e in pool}
    picked += [e for e in by_shape.get((3, 4), []) if e["file_name"] not in used][:short]
    pairs = [{"pair_id": f"p{i:02d}", "file_name": e["file_name"], "sha256": e["sha256"],
              "width": e["width"], "height": e["height"], "grid": e["grid"],
              "question": QUESTIONS[i % len(QUESTIONS)]} for i, e in enumerate(picked)]
    (out / "gate_pairs.json").write_text(json.dumps({"seed": SEED, "pairs": pairs}, indent=1))

    print(f"manifest: {len(entries)} of {len(files)} images; grids "
          f"{dict((f'{r}x{c}', n) for (r, c), n in sorted(shapes.items()))}")
    print(f"gate pairs: {len(pairs)}; grids {Counter(tuple(p['grid']) for p in pairs)}")
    return 0 if len(pairs) == 20 else 1


if __name__ == "__main__":
    raise SystemExit(main())
