"""
CPU preprocessing for image requests: uploaded bytes in, tile pixels out.

This module WRAPS the Hugging Face image processor (`SmolVLMImageProcessor`)
and does not reimplement it. Resizing and resampling are full of small choices
(which filter, where rounding happens, whether antialiasing is on) that teach
nothing about serving, and a one-pixel difference from the reference would make
every correctness gate ambiguous. What this module adds on top is the part the
serving layer cares about:

  * `ProcessorSettings`, the handful of settings that change the output, and
    its `fingerprint()`, which goes into the image hash (`hashing.py`) so that
    the same file under different settings never shares a cache entry;
  * a check that the processor's tile grid equals `tiles.tile_grid`'s
    prediction. The prompt builder and the scheduler size things from the
    prediction, so a disagreement must fail here, loudly, not as a shifted
    image later;
  * a plain result type: tiles as `(n_tiles, 3, 384, 384)` float32 in the order
    the prompt lists them (grid tiles in reading order, global tile last).

`transformers`, `torchvision` and Pillow are imported only when a function that
needs them is called, so importing this module is cheap and works in
environments without the `vlm` extra.

HOW SETTINGS ARE OVERRIDDEN
---------------------------
`longest_edge` is passed to the image processor's own call as
`size={"longest_edge": N}`. That is a declared argument of the image processor,
so it is accepted directly. The `processor_kwargs` warning in `transformers` 5
("Kwargs passed to `processor.__call__` have to be in `processor_kwargs`")
comes from a different entry point, `processor.apply_chat_template(...)`, which
this module never calls: the prompt is built from ids in `prompt.py`.
"""

from __future__ import annotations

import io
import json
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any

from serving.multimodal.tiles import TileGrid, tile_grid

if TYPE_CHECKING:  # pragma: no cover
    import torch

__all__ = [
    "ProcessorSettings",
    "PreprocessedImage",
    "load_image_processor",
    "decode_image",
    "preprocess_image",
    "preprocess_bytes",
]


@dataclass(frozen=True)
class ProcessorSettings:
    """Every image-processor setting that changes the pixels or the tile count."""

    longest_edge: int = 1536
    tile: int = 384
    do_image_splitting: bool = True
    resample: int = 1
    """Pillow filter number. 1 is LANCZOS, the checkpoint's setting."""
    image_mean: tuple[float, ...] = (0.5, 0.5, 0.5)
    image_std: tuple[float, ...] = (0.5, 0.5, 0.5)
    rescale_factor: float = 1 / 255

    def fingerprint(self) -> str:
        """
        A canonical string of the settings, for the image hash. Two settings
        objects that would produce different pixels have different fingerprints.
        """
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    def with_overrides(
        self, *, longest_edge: int | None = None, do_image_splitting: bool | None = None
    ) -> ProcessorSettings:
        """A copy with per-request overrides applied; `None` keeps the current value."""
        out = self
        if longest_edge is not None:
            if longest_edge <= 0:
                raise ValueError(f"longest_edge must be positive, got {longest_edge}")
            out = replace(out, longest_edge=int(longest_edge))
        if do_image_splitting is not None:
            out = replace(out, do_image_splitting=bool(do_image_splitting))
        return out

    @classmethod
    def from_image_processor(cls, image_processor: Any) -> ProcessorSettings:
        """Read the settings a loaded Hugging Face image processor will use by default."""
        resample = image_processor.resample
        return cls(
            longest_edge=int(image_processor.size["longest_edge"]),
            tile=int(image_processor.max_image_size["longest_edge"]),
            do_image_splitting=bool(image_processor.do_image_splitting),
            resample=int(getattr(resample, "value", resample)),
            image_mean=tuple(float(x) for x in image_processor.image_mean),
            image_std=tuple(float(x) for x in image_processor.image_std),
            rescale_factor=float(image_processor.rescale_factor),
        )


@dataclass(frozen=True)
class PreprocessedImage:
    pixel_values: torch.Tensor
    """`(n_tiles, 3, tile, tile)` float32 on the CPU. Global tile last."""
    grid: TileGrid
    width: int
    """Width of the decoded upload, before any resizing."""
    height: int
    settings: ProcessorSettings

    @property
    def n_tiles(self) -> int:
        return int(self.pixel_values.shape[0])


def load_image_processor(weights_dir: str):
    """
    The model's image processor, loaded from its directory. Needs the `vlm`
    extra; `transformers` 5 also needs torchvision to build this class
    (docs/vlm/FINDINGS.md V-004).
    """
    from transformers import AutoImageProcessor

    return AutoImageProcessor.from_pretrained(weights_dir)


def decode_image(image_bytes: bytes):
    """Encoded file bytes -> an RGB Pillow image. Raises `ValueError` on bad input."""
    from PIL import Image, UnidentifiedImageError

    try:
        image = Image.open(io.BytesIO(image_bytes))
        image.load()
    except (UnidentifiedImageError, OSError) as e:
        raise ValueError(f"could not decode image: {e}") from e
    return image.convert("RGB")


def preprocess_image(
    image_processor: Any,
    image: Any,
    *,
    longest_edge: int | None = None,
    do_image_splitting: bool | None = None,
) -> PreprocessedImage:
    """
    Run the Hugging Face image processor on one decoded image.

    `longest_edge` and `do_image_splitting` override the processor's defaults
    for this call only. The returned `settings` are the ones actually used;
    hash with `settings.fingerprint()`.
    """
    settings = ProcessorSettings.from_image_processor(image_processor).with_overrides(
        longest_edge=longest_edge, do_image_splitting=do_image_splitting)
    width, height = image.size
    predicted = tile_grid(
        height, width, longest_edge=settings.longest_edge, tile=settings.tile,
        do_image_splitting=settings.do_image_splitting)

    out = image_processor(
        images=[[image]],
        size={"longest_edge": settings.longest_edge},
        do_image_splitting=settings.do_image_splitting,
        return_row_col_info=True,
        return_tensors="pt",
    )
    pixel_values = out["pixel_values"][0]
    rows, cols = int(out["rows"][0][0]), int(out["cols"][0][0])

    if (rows, cols) != (predicted.rows, predicted.cols):
        raise RuntimeError(
            f"tile grid mismatch for a {width}x{height} image at longest_edge "
            f"{settings.longest_edge}: the image processor made {rows}x{cols}, "
            f"tiles.tile_grid predicted {predicted.rows}x{predicted.cols}")
    want = (predicted.n_tiles, 3, settings.tile, settings.tile)
    if tuple(pixel_values.shape) != want:
        raise RuntimeError(
            f"image processor returned tiles of shape {tuple(pixel_values.shape)}, expected {want}")
    mask = out.get("pixel_attention_mask")
    if mask is not None and not bool(mask.all()):
        # Every tile is a full square, so nothing should be padding. The encoder
        # relies on that: it uses position ids 0..728 and no attention mask.
        raise RuntimeError("image processor marked part of a tile as padding")

    return PreprocessedImage(
        pixel_values=pixel_values.float().contiguous(), grid=predicted,
        width=width, height=height, settings=settings)


def preprocess_bytes(
    image_processor: Any,
    image_bytes: bytes,
    *,
    longest_edge: int | None = None,
    do_image_splitting: bool | None = None,
) -> PreprocessedImage:
    """`decode_image` then `preprocess_image`. Safe to run in a worker thread."""
    return preprocess_image(
        image_processor, decode_image(image_bytes),
        longest_edge=longest_edge, do_image_splitting=do_image_splitting)
