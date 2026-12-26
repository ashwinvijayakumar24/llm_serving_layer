"""
The HTTP layer's half of image serving: turn uploaded image parts into what the
scheduler needs, off the event loop.

THE STAGES, AND WHICH THREAD RUNS THEM
--------------------------------------
    parse      event loop     base64 data URL -> bytes; size and count limits
    inspect    thread pool    read the image header (format, width, height),
                              compute the tile grid and the image hash
    preprocess thread pool    decode, resize, cut tiles (the Hugging Face image
                              processor); skipped when the scheduler says the
                              vectors already exist
    encode     scheduler      vision encoder, as an op inside a step
    prefill    scheduler      the language model

Only `parse` runs on the event loop, and it is a base64 decode. Everything that
touches pixels runs in `MultimodalRuntime.pool`, because the scheduler is a
task on that same loop: a 20 ms resize on the loop is 20 ms in which no
request's next token can be produced.

WHY INSPECT IS SEPARATE FROM PREPROCESS
---------------------------------------
The prompt cannot be built without the tile grid (it decides how many image
positions the prompt holds), and the grid needs only the image's width and
height, which sit in the file header. The hash needs only the bytes. So after
`inspect` the server already knows the image's cache key, and can ask the
scheduler whether encoding will be needed at all. On an image-cache hit the
expensive stage, decoding and resizing, never runs.

WHAT IS REFUSED, AND HOW
------------------------
Every problem with the client's input raises `ImageRequestError`, which carries
the HTTP status: 400 for malformed input, 413 for too large, 415 for a format
this server does not decode. Remote URLs are refused: the server never fetches
anything on a client's behalf.
"""

from __future__ import annotations

import base64
import binascii
import io
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from serving.multimodal.hashing import image_hash
from serving.multimodal.preprocess import ProcessorSettings, preprocess_image
from serving.multimodal.tiles import TOKENS_PER_TILE, TileGrid, expansion_length, tile_grid

__all__ = [
    "ImageInfo",
    "ImageRequestError",
    "MultimodalConfig",
    "MultimodalRuntime",
    "decode_data_url",
    "requested_longest_edge",
]

_FORMATS = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}


class ImageRequestError(ValueError):
    """A problem with the client's image input. `status` is the HTTP status."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


@dataclass
class MultimodalConfig:
    model_id: str = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"
    revision: str = "unknown"
    """Both go into the image hash: vectors from one model mean nothing to another."""
    max_images_per_request: int = 4
    max_image_bytes: int = 20 * 1024 * 1024
    """Per image, encoded file size."""
    max_image_pixels: int = 64_000_000
    """Width x height of the decoded image. Checked from the header, before
    decoding, so a small file that expands to a huge bitmap is refused cheaply."""
    min_longest_edge: int = 384
    max_longest_edge: int = 2304
    """Allowed range of the per-request `longest_edge` override: one tile up to
    a 6 x 6 grid, the largest the vocabulary has row/column markers for."""
    preprocess_workers: int = 4
    tokens_per_tile: int = TOKENS_PER_TILE


@dataclass(frozen=True)
class ImageInfo:
    """What `inspect` learns from an image's bytes without decoding its pixels."""

    key: int
    grid: TileGrid
    width: int
    height: int
    mime: str
    longest_edge: int
    nbytes: int

    @property
    def n_tiles(self) -> int:
        return self.grid.n_tiles

    @property
    def image_tokens(self) -> int:
        return self.grid.image_tokens

    @property
    def expansion_len(self) -> int:
        return expansion_length(self.grid)


def decode_data_url(url: Any, max_bytes: int) -> bytes:
    """`data:image/...;base64,<payload>` -> the file's bytes. Nothing else is accepted."""
    if not isinstance(url, str) or not url:
        raise ImageRequestError("image_url.url must be a non-empty string")
    if not url.startswith("data:"):
        raise ImageRequestError(
            "only base64 data URLs are accepted (data:image/jpeg;base64,...); this "
            "server does not fetch remote images")
    header, sep, payload = url.partition(",")
    if not sep or not header.endswith(";base64"):
        raise ImageRequestError("image data URL must be base64-encoded (…;base64,<data>)")
    # 4 base64 characters carry 3 bytes: refuse an oversize upload before decoding it.
    if len(payload) > (max_bytes * 4) // 3 + 4:
        raise ImageRequestError(
            f"image is larger than the {max_bytes} byte limit", status=413)
    try:
        data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as e:
        raise ImageRequestError(f"image data URL is not valid base64: {e}") from e
    if not data:
        raise ImageRequestError("image data URL is empty")
    if len(data) > max_bytes:
        raise ImageRequestError(
            f"image is {len(data)} bytes; the limit is {max_bytes}", status=413)
    return data


def requested_longest_edge(longest_edge: int | None, mm_processor_kwargs: Any) -> int | None:
    """
    The per-request `longest_edge`, from either spelling:

        "longest_edge": 768                                   (this server's own)
        "mm_processor_kwargs": {"size": {"longest_edge": 768}} (vLLM / Hugging Face)

    Any other processor override is refused by name: silently ignoring one
    would serve a request under settings the client did not ask for.
    """
    edge = longest_edge
    if mm_processor_kwargs is not None:
        if not isinstance(mm_processor_kwargs, dict):
            raise ImageRequestError("mm_processor_kwargs must be an object")
        kw = dict(mm_processor_kwargs)
        size = kw.pop("size", None)
        flat = kw.pop("longest_edge", None)
        if kw:
            raise ImageRequestError(
                f"unsupported mm_processor_kwargs: {sorted(kw)}; only "
                "size.longest_edge can be set per request")
        if size is not None:
            if not isinstance(size, dict) or set(size) - {"longest_edge"}:
                raise ImageRequestError(
                    "mm_processor_kwargs.size must be {\"longest_edge\": <int>}")
            flat = size.get("longest_edge", flat)
        if flat is not None:
            if edge is not None and edge != flat:
                raise ImageRequestError(
                    "longest_edge and mm_processor_kwargs.size.longest_edge disagree")
            edge = flat
    if edge is None:
        return None
    if isinstance(edge, bool) or not isinstance(edge, int):
        raise ImageRequestError("longest_edge must be an integer")
    return edge


@dataclass
class MultimodalRuntime:
    """
    Everything the HTTP layer needs to accept images. Built once at startup.

    `image_processor` is the Hugging Face image processor (or a stand-in with
    the same call, in tests). It is called from pool threads; it holds no
    per-call state.
    """

    image_processor: Any
    config: MultimodalConfig = field(default_factory=MultimodalConfig)
    pool: ThreadPoolExecutor | None = None
    stats: dict[str, float] = field(default_factory=lambda: {
        "inspected": 0, "preprocessed": 0, "preprocess_skipped": 0, "late_preprocess": 0,
        "preprocess_seconds": 0.0, "rejected": 0,
    })

    def __post_init__(self) -> None:
        self.settings = ProcessorSettings.from_image_processor(self.image_processor)
        if self.pool is None:
            self.pool = ThreadPoolExecutor(
                max_workers=max(1, self.config.preprocess_workers),
                thread_name_prefix="mm-preprocess")

    # -- runs in a pool thread ------------------------------------------------

    def settings_for(self, longest_edge: int | None) -> ProcessorSettings:
        cfg = self.config
        if longest_edge is not None and not (
                cfg.min_longest_edge <= longest_edge <= cfg.max_longest_edge):
            raise ImageRequestError(
                f"longest_edge must be between {cfg.min_longest_edge} and "
                f"{cfg.max_longest_edge}, got {longest_edge}")
        return self.settings.with_overrides(longest_edge=longest_edge)

    def inspect(self, data: bytes, longest_edge: int | None = None) -> ImageInfo:
        """Header only: format, size, tile grid, hash. Does not decode pixels."""
        from PIL import Image, UnidentifiedImageError

        settings = self.settings_for(longest_edge)
        try:
            with Image.open(io.BytesIO(data)) as im:
                fmt, (width, height) = im.format, im.size
        except (UnidentifiedImageError, OSError, ValueError) as e:
            raise ImageRequestError(f"could not read the image: {e}") from e
        if fmt not in _FORMATS:
            raise ImageRequestError(
                f"unsupported image format {fmt!r}; send JPEG, PNG or WebP", status=415)
        if width <= 0 or height <= 0:
            raise ImageRequestError("image has no pixels")
        if width * height > self.config.max_image_pixels:
            raise ImageRequestError(
                f"image is {width}x{height} pixels; the limit is "
                f"{self.config.max_image_pixels} pixels in total", status=413)
        grid = tile_grid(height, width, longest_edge=settings.longest_edge,
                         tile=settings.tile, do_image_splitting=settings.do_image_splitting)
        if grid.rows > 6 or grid.cols > 6:
            raise ImageRequestError(
                f"image would be cut into {grid.rows}x{grid.cols} tiles; the model "
                "supports at most 6x6. Use a smaller longest_edge.")
        key = image_hash(data, model_id=self.config.model_id, revision=self.config.revision,
                         processor_fingerprint=settings.fingerprint())
        return ImageInfo(key=key, grid=grid, width=width, height=height, mime=_FORMATS[fmt],
                         longest_edge=settings.longest_edge, nbytes=len(data))

    def preprocess(self, data: bytes, info: ImageInfo) -> tuple[Any, float]:
        """Decode and cut tiles. Returns `(pixel_values, seconds)`."""
        from PIL import Image, UnidentifiedImageError

        t0 = time.perf_counter()
        try:
            image = Image.open(io.BytesIO(data))
            image.load()
            image = image.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as e:
            raise ImageRequestError(f"could not decode the image: {e}") from e
        out = preprocess_image(self.image_processor, image, longest_edge=info.longest_edge)
        if out.grid != info.grid:
            raise RuntimeError(
                f"tile grid changed between inspect ({info.grid.rows}x{info.grid.cols}) "
                f"and preprocess ({out.grid.rows}x{out.grid.cols})")
        return out.pixel_values, time.perf_counter() - t0

    # -- metrics ----------------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        s = self.stats
        return {
            "images_inspected_total": int(s["inspected"]),
            "images_preprocessed_total": int(s["preprocessed"]),
            "preprocess_skipped_total": int(s["preprocess_skipped"]),
            "late_preprocess_total": int(s["late_preprocess"]),
            "preprocess_seconds_total": round(s["preprocess_seconds"], 6),
            "image_requests_rejected_total": int(s["rejected"]),
            "max_images_per_request": self.config.max_images_per_request,
            "max_image_bytes": self.config.max_image_bytes,
            "default_longest_edge": self.settings.longest_edge,
            "preprocess_workers": self.config.preprocess_workers,
        }
