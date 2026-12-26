"""
The vision half of SmolVLM2: a SigLIP "so400m" encoder and the connector that
turns its output into language-model embeddings. Written as plain functions
over a dictionary of tensors, in the same style as `serving/model/llama.py`.

WHAT IT COMPUTES
----------------
Input: a batch of tiles, `(n_tiles, 3, 384, 384)`, already resized and
normalized by the image processor. Output: `(n_tiles, 81, 2048)`, the vectors
that replace the embeddings at each tile's 81 `<image>` positions.

  1. Patch convolution. A 14 x 14 convolution with stride 14 cuts the tile into
     27 x 27 = 729 patches of width 1152. (27 * 14 = 378, so the last 6 pixels
     on the right and bottom edges are never read.)
  2. A learned position vector is added to each patch.
  3. 27 pre-norm transformer layers: LayerNorm, self-attention over all 729
     patches (no mask, every patch sees every patch), residual; LayerNorm, a
     two-layer MLP with tanh-approximated GELU, residual.
  4. A final LayerNorm (`post_layernorm`). There is no pooling head.
  5. Pixel shuffle with factor 3: each 3 x 3 block of neighbouring patches is
     concatenated into one vector of width 9 * 1152 = 10368. 729 patches become
     81 vectors.
  6. One linear layer without bias maps 10368 to 2048.

WHY A FUNCTION OVER A WEIGHTS DICTIONARY
----------------------------------------
The serving layer needs to batch tiles from different requests, time this stage
on its own, and cap how many tiles run per scheduler step. A function that
takes "any number of tiles" and holds no state makes all three a slicing
decision in the caller.

Tensor names are the checkpoint's own (`model.vision_model.*`,
`model.connector.*`), checked against the safetensors header of
`HuggingFaceTB/SmolVLM2-2.2B-Instruct` and against `transformers`
`models/smolvlm/modeling_smolvlm.py`.

POSITION IDS, AND A TRAP IN THE REFERENCE
-----------------------------------------
Every tile is a full 384-pixel square, so the position of patch (row, col) is
`row * 27 + col`: the ids are simply 0 to 728. That is what this module uses by
default.

The Hugging Face module reaches the same ids by a longer route built for images
of any shape: it turns each patch index into a fraction (`i / 27`) and looks up
which of 27 buckets the fraction falls in. In `transformers` 5.10 the fractions
are cast to the model's number format before the lookup while the bucket
boundaries stay in fp32. In fp32 the result is 0 to 728. In fp16 and bf16 the
rounded fractions land on the wrong side of some boundaries, and the reference
uses REPEATED ids (for example 0, 1, 2, 2, 4, 4, 5, 7, ... along a row). So a
half-precision Hugging Face model does not see the positions the fp32 model
sees. `hf_position_ids` reproduces that arithmetic so a gate can compare like
with like; pass its result as `position_ids` to match a half-precision
reference. Older releases without the cast give 0 to 728 in every format.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

__all__ = [
    "VisionConfig",
    "SO400M",
    "VISION_PREFIX",
    "CONNECTOR_WEIGHT",
    "vision_weight_names",
    "config_from_weights",
    "pixel_shuffle",
    "hf_position_ids",
    "encode_tiles",
    "connect",
    "encode_images",
]

VISION_PREFIX = "model.vision_model"
CONNECTOR_WEIGHT = "model.connector.modality_projection.proj.weight"


@dataclass(frozen=True)
class VisionConfig:
    n_layers: int = 27
    hidden: int = 1152
    n_heads: int = 16
    mlp: int = 4304
    patch: int = 14
    image: int = 384
    scale: int = 3
    """Pixel-shuffle factor: `scale x scale` patches merge into one vector."""
    eps: float = 1e-6
    out_dim: int = 2048

    @property
    def side(self) -> int:
        """Patches along one edge of a tile."""
        return self.image // self.patch

    @property
    def n_patches(self) -> int:
        return self.side * self.side

    @property
    def tokens_per_tile(self) -> int:
        return (self.side // self.scale) ** 2


SO400M = VisionConfig()
"""SmolVLM2 2.2B: 729 patches and 81 output vectors per tile."""


def vision_weight_names(config: VisionConfig = SO400M) -> list[str]:
    """Every tensor name `encode_images` reads. The loader can use it as a checklist."""
    v = VISION_PREFIX
    names = [
        f"{v}.embeddings.patch_embedding.weight",
        f"{v}.embeddings.patch_embedding.bias",
        f"{v}.embeddings.position_embedding.weight",
    ]
    for i in range(config.n_layers):
        p = f"{v}.encoder.layers.{i}"
        for part in ("layer_norm1", "layer_norm2", "self_attn.q_proj", "self_attn.k_proj",
                     "self_attn.v_proj", "self_attn.out_proj", "mlp.fc1", "mlp.fc2"):
            names += [f"{p}.{part}.weight", f"{p}.{part}.bias"]
    names += [f"{v}.post_layernorm.weight", f"{v}.post_layernorm.bias", CONNECTOR_WEIGHT]
    return names


def config_from_weights(
    weights: dict[str, torch.Tensor], *, n_heads: int = 16, eps: float = 1e-6
) -> VisionConfig:
    """
    Read every size that a tensor shape can tell us. The head count and the
    LayerNorm epsilon are not stored in any shape, so they are arguments.
    """
    v = VISION_PREFIX
    conv = weights[f"{v}.embeddings.patch_embedding.weight"]
    pos = weights[f"{v}.embeddings.position_embedding.weight"]
    hidden, patch = conv.shape[0], conv.shape[-1]
    side = round(pos.shape[0] ** 0.5)
    n_layers = 0
    while f"{v}.encoder.layers.{n_layers}.layer_norm1.weight" in weights:
        n_layers += 1
    proj = weights[CONNECTOR_WEIGHT]
    scale = round((proj.shape[1] / hidden) ** 0.5)
    # The real model uses 384-pixel tiles with 27 patches: 27 * 14 = 378, not
    # 384. The image size cannot be recovered from shapes, so use the smallest
    # size that gives `side` patches unless it is the so400m geometry.
    image = 384 if (side, patch) == (27, 14) else side * patch
    return VisionConfig(
        n_layers=n_layers, hidden=hidden, n_heads=n_heads,
        mlp=weights[f"{v}.encoder.layers.0.mlp.fc1.weight"].shape[0],
        patch=patch, image=image, scale=scale, eps=eps, out_dim=proj.shape[0],
    )


def pixel_shuffle(x: torch.Tensor, scale: int) -> torch.Tensor:
    """
    `(batch, side * side, dim)` -> `(batch, (side / scale) ** 2, dim * scale ** 2)`.

    Patches are in reading order (row by row). Output vector number
    `i * (side / scale) + j` is the concatenation of the `scale x scale` block
    whose top-left patch is `(i * scale, j * scale)`, itself read row by row:
    `(0, 0), (0, 1), (0, 2), (1, 0), ...`. This is the ordering of
    `SmolVLMConnector.pixel_shuffle`, written as one reshape.
    """
    batch, seq, dim = x.shape
    side = round(seq ** 0.5)
    if side * side != seq or side % scale:
        raise ValueError(f"cannot pixel-shuffle {seq} patches by a factor of {scale}")
    out = side // scale
    x = x.reshape(batch, out, scale, out, scale, dim)     # (b, i, di, j, dj, d)
    x = x.permute(0, 1, 3, 2, 4, 5)                       # (b, i, j, di, dj, d)
    return x.reshape(batch, out * out, scale * scale * dim)


def hf_position_ids(dtype: torch.dtype, side: int = 27) -> torch.Tensor:
    """
    The position ids `transformers` 5.10 computes for one full tile when the
    model runs in `dtype`. See the module docstring: 0 to `side**2 - 1` in
    fp32, repeated ids in fp16 and bf16. Returns a CPU int64 tensor.
    """
    boundaries = torch.arange(1 / side, 1.0, 1 / side)
    step = 1.0 / torch.tensor([side])                     # int -> fp32, as in the reference
    coords = torch.arange(side, dtype=torch.float32)[None, :] * step[:, None]
    coords = torch.clamp(coords, max=(1.0 - 1e-6)).to(dtype)
    bucket = torch.bucketize(coords, boundaries, right=True)[0]
    return (bucket[:, None] * side + bucket[None, :]).reshape(-1)


def _layer_norm(x: torch.Tensor, w: dict[str, torch.Tensor], name: str, eps: float):
    return F.layer_norm(x, (x.shape[-1],), w[f"{name}.weight"], w[f"{name}.bias"], eps)


def _linear(x: torch.Tensor, w: dict[str, torch.Tensor], name: str) -> torch.Tensor:
    return F.linear(x, w[f"{name}.weight"], w[f"{name}.bias"])


def encode_tiles(
    weights: dict[str, torch.Tensor],
    pixel_values: torch.Tensor,
    *,
    config: VisionConfig = SO400M,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    The encoder alone: `(n_tiles, 3, image, image)` -> `(n_tiles, n_patches, hidden)`,
    after `post_layernorm`. Pixels are cast to the weights' number format.

    `position_ids` is `(n_patches,)` and defaults to 0 .. n_patches - 1.
    """
    v = VISION_PREFIX
    conv_w = weights[f"{v}.embeddings.patch_embedding.weight"]
    if pixel_values.ndim != 4 or tuple(pixel_values.shape[1:]) != (3, config.image, config.image):
        raise ValueError(
            f"expected tiles of shape (n, 3, {config.image}, {config.image}), "
            f"got {tuple(pixel_values.shape)}")
    n_tiles = pixel_values.shape[0]
    x = pixel_values.to(device=conv_w.device, dtype=conv_w.dtype)

    x = F.conv2d(x, conv_w, weights[f"{v}.embeddings.patch_embedding.bias"], stride=config.patch)
    x = x.flatten(2).transpose(1, 2)                      # (n_tiles, n_patches, hidden)

    pos_table = weights[f"{v}.embeddings.position_embedding.weight"]
    if position_ids is None:
        pos = pos_table[: config.n_patches]
    else:
        if position_ids.shape != (config.n_patches,):
            raise ValueError(f"position_ids must have shape ({config.n_patches},)")
        pos = pos_table[position_ids.to(pos_table.device)]
    x = x + pos

    head_dim = config.hidden // config.n_heads
    shape = (n_tiles, config.n_patches, config.n_heads, head_dim)
    for i in range(config.n_layers):
        p = f"{v}.encoder.layers.{i}"
        h = _layer_norm(x, weights, f"{p}.layer_norm1", config.eps)
        q = _linear(h, weights, f"{p}.self_attn.q_proj").view(shape).transpose(1, 2)
        k = _linear(h, weights, f"{p}.self_attn.k_proj").view(shape).transpose(1, 2)
        val = _linear(h, weights, f"{p}.self_attn.v_proj").view(shape).transpose(1, 2)
        h = F.scaled_dot_product_attention(q, k, val)     # (n_tiles, heads, patches, head_dim)
        h = h.transpose(1, 2).reshape(n_tiles, config.n_patches, config.hidden)
        x = x + _linear(h, weights, f"{p}.self_attn.out_proj")

        h = _layer_norm(x, weights, f"{p}.layer_norm2", config.eps)
        h = F.gelu(_linear(h, weights, f"{p}.mlp.fc1"), approximate="tanh")
        x = x + _linear(h, weights, f"{p}.mlp.fc2")

    return _layer_norm(x, weights, f"{v}.post_layernorm", config.eps)


def connect(
    weights: dict[str, torch.Tensor],
    hidden_states: torch.Tensor,
    *,
    config: VisionConfig = SO400M,
) -> torch.Tensor:
    """Connector alone: `(n_tiles, n_patches, hidden)` -> `(n_tiles, tokens_per_tile, out_dim)`."""
    return F.linear(pixel_shuffle(hidden_states, config.scale), weights[CONNECTOR_WEIGHT])


@torch.inference_mode()
def encode_images(
    weights: dict[str, torch.Tensor],
    pixel_values: torch.Tensor,
    *,
    config: VisionConfig = SO400M,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Encoder and connector: `(n_tiles, 3, 384, 384)` -> `(n_tiles, 81, 2048)`.

    Tiles may come from any number of images and requests; row `t` of the
    output depends only on tile `t`. The vectors for one image are its tiles'
    rows in order, flattened to `(n_tiles * 81, 2048)`.
    """
    hidden = encode_tiles(weights, pixel_values, config=config, position_ids=position_ids)
    return connect(weights, hidden, config=config)
