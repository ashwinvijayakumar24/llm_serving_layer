"""
The vision encoder as the executor sees it: tiles in, image vectors out.

`serving/model/siglip.py` is the arithmetic (plain functions over a weights
dictionary). This module is the small object the executor holds: it remembers
the weights, the position ids to use and the number format the language model
wants, so that an `EncodeImages` op needs nothing but pixels.

POSITION IDS (docs/vlm/FINDINGS.md V-011)
-----------------------------------------
Every tile is a full 384-pixel square, so the correct position ids are 0 to
728, and that is the default. A Hugging Face model running in fp16 computes
different (repeated) ids because of a rounding step. `position_ids` lets a gate
reproduce that choice with `siglip.hf_position_ids(torch.float16)`; serving uses
whichever the G1 and G2 gates select.
"""

from __future__ import annotations

import torch

from serving.model import siglip

__all__ = ["VisionEncoder"]


class VisionEncoder:
    def __init__(
        self,
        weights: dict[str, torch.Tensor],
        *,
        out_dtype: torch.dtype | None = None,
        position_ids: torch.Tensor | None = None,
        config: siglip.VisionConfig | None = None,
    ):
        self.weights = weights
        self.config = config or siglip.config_from_weights(weights)
        self.position_ids = position_ids
        probe = weights[siglip.CONNECTOR_WEIGHT]
        self.device = probe.device
        self.dtype = probe.dtype
        self.out_dtype = out_dtype or probe.dtype

    @property
    def tokens_per_tile(self) -> int:
        return self.config.tokens_per_tile

    def weight_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.weights.values())

    def encode(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """`(n_tiles, 3, 384, 384)` on any device -> `(n_tiles, 81, hidden)` in
        `out_dtype` on the weights' device."""
        out = siglip.encode_images(
            self.weights, pixel_values, config=self.config, position_ids=self.position_ids)
        return out.to(self.out_dtype)
