"""
Shared rig for the image-path CPU tests (test_mm_scheduler.py, test_mm_cache.py).

REAL: the scheduler, the encode stage, the image cache, the radix prefix cache,
the block allocator, `PagedTorchBackend`, batch assembly and the executor.

FAKE: the weights. `TinyMMModel` is `tests/test_preemption.py`'s two-layer paged
attention stack plus the one thing the image path adds to a model: an embedding
override. `FakeVision` is a deterministic "encoder": a fixed random projection
of each tile's pixels, so different pixels give different vectors, the same
pixels always give the same vectors, and a tile's vectors depend on that tile
alone (the property `siglip.encode_images` documents).

Image prompts here are not SmolVLM2's layout (its marker ids do not fit a
64-token vocabulary). They are text ids with runs of virtual ids in between,
which is all the scheduler, the caches and batch assembly ever see.
"""

from __future__ import annotations

import torch

from serving.backends.paged_torch import PagedTorchBackend
from serving.cache.radix import RadixCache
from serving.memory.allocator import BlockAllocator
from serving.multimodal import virtual_ids as vids
from serving.multimodal.image_cache import ImageCache
from serving.scheduler.scheduler import Request, RequestImage, Scheduler, SchedulerConfig
from tests.test_preemption import (
    BLOCK,
    D_MODEL,
    DTYPE,
    HEAD_DIM,
    N_HEADS,
    N_KV_HEADS,
    N_LAYERS,
    VOCAB,
    TinyPagedModel,
)

torch.set_num_threads(1)

IMAGE_TOKEN = VOCAB - 1          # the tiny model's `<image>` placeholder
PER_TILE = 5                     # vectors per tile (81 in the real model)
TILE_PIXELS = (3, 4, 4)


class TinyMMModel(TinyPagedModel):
    """The tiny paged model with `forward_varlen`'s image arguments."""

    image_token = IMAGE_TOKEN

    def __init__(self, seed: int = 20260801):
        super().__init__(seed)
        self.forwards = 0
        self.spliced_rows = 0

    def forward_varlen(self, tokens, meta, backend, embed_rows=None, embed_values=None):
        self.forwards += 1
        if embed_rows is None:
            return super().forward_varlen(tokens, meta, backend)
        # Splice by extending the table: row VOCAB + i is the i'th override.
        # Same arithmetic as overwriting the looked-up rows, and it lets the
        # parent's forward pass run unmodified.
        self.spliced_rows += int(embed_rows.numel())
        assert bool((tokens[embed_rows] == self.image_token).all()), \
            "override on a non-image row"
        table = self.emb
        try:
            self.emb = torch.cat([table, embed_values.to(DTYPE)])
            tokens = tokens.clone()
            tokens[embed_rows] = table.shape[0] + torch.arange(embed_rows.numel())
            return super().forward_varlen(tokens, meta, backend)
        finally:
            self.emb = table


class FakeVision:
    """Deterministic stand-in for the encoder and connector."""

    def __init__(self, seed: int = 7):
        g = torch.Generator().manual_seed(seed)
        n_in = TILE_PIXELS[0] * TILE_PIXELS[1] * TILE_PIXELS[2]
        self.proj = torch.randn(n_in, PER_TILE * D_MODEL, generator=g, dtype=DTYPE) * 0.3
        self.calls: list[int] = []          # tiles per encoder call

    @property
    def tiles(self) -> int:
        return sum(self.calls)

    def encode(self, pixel_values: torch.Tensor) -> torch.Tensor:
        n = pixel_values.shape[0]
        self.calls.append(n)
        flat = pixel_values.reshape(n, -1).to(DTYPE)
        return torch.tanh(flat @ self.proj).reshape(n, PER_TILE, D_MODEL)


def pixels_for(seed: int, n_tiles: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(1000 + seed)
    return torch.randn(n_tiles, *TILE_PIXELS, generator=g)


def image_key(seed: int) -> int:
    """A 128-bit key per test image. Different seeds differ in many bits."""
    return (0x9E3779B97F4A7C15F39CC0605CEDC834 * (seed + 1)) % (1 << 128)


def make_image(seed: int, n_tiles: int = 3, *, with_pixels: bool = True) -> RequestImage:
    return RequestImage(
        key=image_key(seed), n_tiles=n_tiles, tokens_per_tile=PER_TILE,
        pixel_values=pixels_for(seed, n_tiles) if with_pixels else None)


def image_prompt(seed: int, n_tiles: int = 3, *, before=(1, 2, 3), question=(10, 11, 12),
                 marker: int = 40) -> list[int]:
    """`before` + per tile [marker, 5 virtual ids] + `question`."""
    ids = list(before)
    key = image_key(seed)
    for t in range(n_tiles):
        ids.append(marker + t)
        ids.extend(vids.virtual_ids(key, PER_TILE, t * PER_TILE))
    return ids + list(question)


class Stack:
    def __init__(self, model=None, *, num_blocks: int = 512, prefix_cache: bool = False,
                 image_cache_bytes: int = 0, vision: FakeVision | None = None, **cfg):
        self.model = model or TinyMMModel()
        self.alloc = BlockAllocator(num_blocks=num_blocks, block_size=BLOCK)
        self.backend = PagedTorchBackend(
            num_layers=N_LAYERS, num_blocks=num_blocks, block_size=BLOCK,
            n_kv_heads=N_KV_HEADS, n_heads=N_HEADS, head_dim=HEAD_DIM,
            device="cpu", dtype=DTYPE)
        self.prefix = RadixCache(self.alloc, block_copy=self.backend.copy_block) \
            if prefix_cache else None
        self.image_cache = ImageCache(image_cache_bytes, dtype=DTYPE)
        self.sched = Scheduler(self.model, self.backend, self.alloc, SchedulerConfig(**cfg),
                               prefix_cache=self.prefix, image_cache=self.image_cache)
        self.vision = vision or FakeVision()
        self.sched.executor.vision = self.vision
        self.sched.executor.image_token_id = IMAGE_TOKEN

    def add(self, rid: str, prompt: list[int], images=None, max_tokens: int = 12, **kw) -> Request:
        req = Request(request_id=rid, prompt_ids=list(prompt), max_tokens=max_tokens,
                      ignore_eos=True, images=images, **kw)
        assert self.sched.add_request(req)
        return req

    def run(self, max_steps: int = 5000) -> dict[str, list[int]]:
        steps = self.sched.run_until_idle(max_steps=max_steps)
        assert steps < max_steps, "scheduler did not go idle"
        return {r.request_id: list(r.output_ids) for r in self.sched.finished}

    def leak_check(self) -> None:
        if self.prefix is not None:
            self.prefix.clear()
        assert self.alloc.num_used == 0, f"{self.alloc.num_used} blocks leaked"
        self.image_cache.check_invariants()
        assert self.image_cache.bytes_pinned == 0, "an image is still pinned"
        assert not self.sched.encoding and not self.sched.encode_stage.jobs


# ---------------------------------------------------------------------------
# Server rig: the real SmolVLM2 prompt layout over a fake model
# ---------------------------------------------------------------------------

SMOL_VOCAB = 49280
SMOL_IMAGE_TOKEN = 49190
SMOL_STOP = 49279


class SmolShapedModel(TinyMMModel):
    """
    The tiny model with SmolVLM2's INPUT vocabulary (49,280 ids), so prompts
    built by the real prompt builder (marker ids near 49,189) can be embedded.
    It still generates ids below 64.
    """

    image_token = SMOL_IMAGE_TOKEN

    def __init__(self, seed: int = 20260801):
        super().__init__(seed)
        g = torch.Generator().manual_seed(seed + 1)
        self.emb = torch.randn(SMOL_VOCAB, D_MODEL, generator=g, dtype=DTYPE) * 0.4


class PooledVision:
    """Fake encoder for real-size tiles: average-pool each 384-pixel tile to
    4 x 4, then a fixed random projection to 81 vectors."""

    def __init__(self, seed: int = 11, per_tile: int = 81):
        g = torch.Generator().manual_seed(seed)
        self.per_tile = per_tile
        self.proj = torch.randn(48, per_tile * D_MODEL, generator=g, dtype=DTYPE) * 0.5
        self.calls: list[int] = []

    @property
    def tiles(self) -> int:
        return sum(self.calls)

    def encode(self, pixel_values: torch.Tensor) -> torch.Tensor:
        n = pixel_values.shape[0]
        self.calls.append(n)
        pooled = torch.nn.functional.adaptive_avg_pool2d(pixel_values.to(DTYPE), 4)
        return torch.tanh(pooled.reshape(n, 48) @ self.proj).reshape(n, self.per_tile, D_MODEL)


class PilImageProcessor:
    """
    Stand-in for the Hugging Face image processor with the same call and the
    same tile order (grid tiles in reading order, global tile last), built on
    Pillow alone. Pixels depend on the image, which is all the tests need; the
    resampling is NOT the real processor's.
    """

    size = {"longest_edge": 1536}
    max_image_size = {"longest_edge": 384}
    do_image_splitting = True
    resample = 1
    image_mean = [0.5, 0.5, 0.5]
    image_std = [0.5, 0.5, 0.5]
    rescale_factor = 1 / 255

    def __init__(self):
        self.calls: list[dict] = []

    def __call__(self, images, size, do_image_splitting, return_row_col_info, return_tensors):
        import threading

        import numpy as np
        from PIL import Image

        from serving.multimodal.tiles import tile_grid

        img = images[0][0]
        w, h = img.size
        g = tile_grid(h, w, longest_edge=size["longest_edge"],
                      do_image_splitting=do_image_splitting)
        self.calls.append({"thread": threading.current_thread().name,
                           "longest_edge": size["longest_edge"], "tiles": g.n_tiles})

        def to_tensor(im):
            arr = np.asarray(im, dtype=np.float32) / 255.0
            return (torch.from_numpy(arr).permute(2, 0, 1) - 0.5) / 0.5

        tiles = []
        if g.split:
            big = to_tensor(img.resize((g.snapped[1], g.snapped[0]), Image.BILINEAR))
            for r in range(g.rows):
                for c in range(g.cols):
                    tiles.append(big[:, r * 384:(r + 1) * 384, c * 384:(c + 1) * 384])
        tiles.append(to_tensor(img.resize((384, 384), Image.BILINEAR)))
        return {"pixel_values": torch.stack(tiles)[None], "rows": [[g.rows]], "cols": [[g.cols]],
                "pixel_attention_mask": torch.ones(1, len(tiles), 384, 384)}


class SmolLikeTokenizer:
    """
    Character-level stand-in for the SmolVLM2 tokenizer. The four special
    strings the prompt layout uses map to their real ids; every other character
    is one token. Generated ids (below 64) decode to `t<id> `.
    """

    SPECIALS = {"<|im_start|>": 1, "<end_of_utterance>": SMOL_STOP,
                "<image>": SMOL_IMAGE_TOKEN, "<fake_token_around_image>": 49189}

    def __init__(self):
        self.texts: list[str] = []

    def encode_text(self, text: str) -> list[int]:
        import re

        self.texts.append(text)
        ids: list[int] = []
        pattern = "(" + "|".join(re.escape(k) for k in self.SPECIALS) + ")"
        for piece in re.split(pattern, text):
            if piece in self.SPECIALS:
                ids.append(self.SPECIALS[piece])
            else:
                ids.extend(198 if ch == "\n" else 1000 + (ord(ch) % 5000) for ch in piece)
        return ids

    def encode_chat(self, messages) -> list[int]:
        from serving.multimodal import prompt as P

        return P.build_chat_ids([(m["role"], [m["content"]]) for m in messages], (),
                                self.encode_text)

    def decode(self, token_ids) -> str:
        return "".join("" if t == SMOL_STOP else f"t{t} " for t in token_ids)


def png_bytes(seed: int, width: int = 64, height: int = 48, fmt: str = "PNG") -> bytes:
    """A small picture whose content depends on `seed`."""
    import io

    from PIL import Image

    img = Image.new("RGB", (width, height))
    px = img.load()
    for y in range(height):
        for x in range(width):
            px[x, y] = ((seed * 53 + x * 3) % 256, (seed * 97 + y * 5) % 256,
                        (seed * 31 + x + y) % 256)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()
