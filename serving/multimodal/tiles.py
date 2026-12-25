"""
Tile geometry for SmolVLM2 / Idefics3-style image processors: how many 384-pixel
tiles an image becomes, and how many prompt positions that costs.

WHY THIS IS ITS OWN MODULE
--------------------------
The number of prompt positions an image occupies is decided on the CPU, by
integer arithmetic on the image's width and height, before any pixel is read by
a model. Three parts of the system need that number and must agree on it:

  * the prompt builder, which writes exactly that many placeholder positions;
  * the scheduler's admission check, which sizes KV blocks from prompt length;
  * the vision encoder, which must return exactly that many vectors.

A disagreement is a shape error at best and a shifted image at worst, so the
arithmetic lives in one place and is tested against the Hugging Face processor
(`scripts/vlm/hf_reference.py --processor-only`).

THE ALGORITHM (transformers `image_processing_smolvlm.py`)
---------------------------------------------------------
  1. Resize so the LONGEST edge equals `longest_edge` (1536 by default). Small
     images are upscaled. The other edge follows the aspect ratio and is rounded
     up to an even number.
  2. Round the longer edge up to a multiple of `tile` (384), recompute the
     shorter edge from the aspect ratio, and round it up to a multiple too.
  3. If the result is larger than one tile, cut it into `rows x cols` tiles and
     append one more tile: the whole image squashed to `tile x tile` (the
     "global" tile). Otherwise there is a single tile and rows = cols = 0.

At the default `longest_edge` the long side is always 4 tiles, so the cost
depends on ASPECT RATIO, not on the input resolution. That is the fact the
"tokens per image" experiment (E1) is built around.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ["TileGrid", "tile_grid", "expansion_length", "TOKENS_PER_TILE"]

TOKENS_PER_TILE = 81
"""(384 // 14) ** 2 = 729 patches, merged 3 x 3 by the pixel shuffle."""

_MAX_EDGE = 4096  # the processor's hard cap; never reached at the defaults


@dataclass(frozen=True)
class TileGrid:
    rows: int
    """Tile rows. 0 means the image was not split (one tile only)."""
    cols: int
    resized: tuple[int, int]
    """(height, width) after step 1."""
    snapped: tuple[int, int]
    """(height, width) after step 2: both multiples of the tile size."""

    @property
    def split(self) -> bool:
        return self.rows > 0

    @property
    def n_tiles(self) -> int:
        """Tiles the encoder runs on, including the global tile."""
        return self.rows * self.cols + 1

    @property
    def image_tokens(self) -> int:
        """Prompt positions that receive image vectors."""
        return self.n_tiles * TOKENS_PER_TILE


def tile_grid(
    height: int,
    width: int,
    *,
    longest_edge: int = 1536,
    tile: int = 384,
    do_image_splitting: bool = True,
) -> TileGrid:
    if height <= 0 or width <= 0:
        raise ValueError(f"image size must be positive, got {width}x{height}")

    # Step 1: longest edge -> `longest_edge`, other edge even.
    aspect = width / height
    if width >= height:
        w = longest_edge
        h = int(w / aspect)
        h += h % 2
    else:
        h = longest_edge
        w = int(h * aspect)
        w += w % 2
    h, w = min(h, _MAX_EDGE), min(w, _MAX_EDGE)
    h, w = max(h, 1), max(w, 1)
    resized = (h, w)

    if not do_image_splitting:
        return TileGrid(rows=0, cols=0, resized=resized, snapped=(tile, tile))

    # Step 2: snap both edges up to a multiple of the tile size.
    aspect = w / h
    if w >= h:
        w2 = math.ceil(w / tile) * tile
        h2 = math.ceil(int(w2 / aspect) / tile) * tile
    else:
        h2 = math.ceil(h / tile) * tile
        w2 = math.ceil(int(h2 * aspect) / tile) * tile

    # Step 3: split only if larger than one tile.
    if h2 > tile or w2 > tile:
        return TileGrid(rows=h2 // tile, cols=w2 // tile, resized=resized, snapped=(h2, w2))
    return TileGrid(rows=0, cols=0, resized=resized, snapped=(h2, w2))


def expansion_length(grid: TileGrid) -> int:
    """
    Prompt positions ONE image occupies, markers included.

    Unsplit: `<fake><global-img>` + 81 + `<fake>` = 84.

    Split: each tile is `<fake><row_r_col_c>` + 81 = 83; each row ends with a
    newline; then a newline, `<fake><global-img>` + 81 + `<fake>`. The last
    row's newline and the one after it tokenize as ONE token ("\\n\\n"), so the
    newlines cost `rows`, not `rows + 1`.
    """
    if not grid.split:
        return TOKENS_PER_TILE + 3
    return grid.rows * grid.cols * (TOKENS_PER_TILE + 2) + grid.rows + (TOKENS_PER_TILE + 3)
