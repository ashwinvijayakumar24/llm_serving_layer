"""
The hand-written vision encoder and connector, on the CPU with random weights.

Three kinds of check:

  * shapes, at a tiny size and at the real widths (one layer, so it stays fast);
  * the pixel-shuffle ordering, against a loop written independently here and
    against the Hugging Face connector's own method;
  * numbers: a small randomly initialised Hugging Face SmolVLM model, whose
    `state_dict()` is fed to our functions unchanged. That also proves the
    tensor names, because the dictionary keys are the checkpoint's.

The Hugging Face checks skip when `transformers` has no SmolVLM classes.
"""

import pytest
import torch

from serving.model import siglip as S

TINY = S.VisionConfig(n_layers=2, hidden=32, n_heads=4, mlp=48, patch=14, image=84,
                      scale=3, eps=1e-6, out_dim=24)


def random_weights(cfg: S.VisionConfig, seed: int = 0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    v = S.VISION_PREFIX
    shapes = {
        f"{v}.embeddings.patch_embedding.weight": (cfg.hidden, 3, cfg.patch, cfg.patch),
        f"{v}.embeddings.patch_embedding.bias": (cfg.hidden,),
        f"{v}.embeddings.position_embedding.weight": (cfg.n_patches, cfg.hidden),
        f"{v}.post_layernorm.weight": (cfg.hidden,),
        f"{v}.post_layernorm.bias": (cfg.hidden,),
        S.CONNECTOR_WEIGHT: (cfg.out_dim, cfg.hidden * cfg.scale ** 2),
    }
    for i in range(cfg.n_layers):
        p = f"{v}.encoder.layers.{i}"
        for norm in ("layer_norm1", "layer_norm2"):
            shapes[f"{p}.{norm}.weight"] = (cfg.hidden,)
            shapes[f"{p}.{norm}.bias"] = (cfg.hidden,)
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            shapes[f"{p}.self_attn.{proj}.weight"] = (cfg.hidden, cfg.hidden)
            shapes[f"{p}.self_attn.{proj}.bias"] = (cfg.hidden,)
        shapes[f"{p}.mlp.fc1.weight"] = (cfg.mlp, cfg.hidden)
        shapes[f"{p}.mlp.fc1.bias"] = (cfg.mlp,)
        shapes[f"{p}.mlp.fc2.weight"] = (cfg.hidden, cfg.mlp)
        shapes[f"{p}.mlp.fc2.bias"] = (cfg.hidden,)
    w = {}
    for name, shape in shapes.items():
        t = torch.randn(shape, generator=g) * 0.05
        if name.endswith("norm.weight") or "layer_norm" in name and name.endswith(".weight"):
            t = t + 1.0
        w[name] = t.to(dtype)
    return w


# --------------------------------------------------------------------------- #
# shapes and bookkeeping
# --------------------------------------------------------------------------- #

def test_so400m_geometry():
    c = S.SO400M
    assert (c.n_layers, c.hidden, c.n_heads, c.mlp) == (27, 1152, 16, 4304)
    assert (c.patch, c.image) == (14, 384)
    assert (c.side, c.n_patches, c.tokens_per_tile, c.out_dim) == (27, 729, 81, 2048)
    assert c.hidden * c.scale ** 2 == 10368


def test_tiny_shapes():
    w = random_weights(TINY)
    px = torch.randn(5, 3, 84, 84)
    hidden = S.encode_tiles(w, px, config=TINY)
    assert hidden.shape == (5, 36, 32)
    out = S.encode_images(w, px, config=TINY)
    assert out.shape == (5, 4, 24)
    assert torch.isfinite(out).all()
    assert torch.equal(out, S.connect(w, hidden, config=TINY))


def test_real_widths_one_layer():
    """Full so400m widths: 384-pixel tiles, 729 patches, 10368 -> 2048. One layer."""
    cfg = S.VisionConfig(n_layers=1)
    w = random_weights(cfg)
    out = S.encode_images(w, torch.randn(2, 3, 384, 384), config=cfg)
    assert out.shape == (2, 81, 2048)
    assert torch.isfinite(out).all()


def test_weight_names_cover_exactly_what_is_read():
    w = random_weights(TINY)
    assert sorted(S.vision_weight_names(TINY)) == sorted(w)
    names = S.vision_weight_names()
    assert len(names) == 3 + 27 * 16 + 2 + 1
    assert "model.connector.modality_projection.proj.weight" in names
    assert "model.vision_model.encoder.layers.26.mlp.fc2.bias" in names
    assert all(n.startswith(("model.vision_model.", "model.connector.")) for n in names)

    class Recording(dict):
        def __init__(self, *a):
            super().__init__(*a)
            self.read = set()

        def __getitem__(self, k):
            self.read.add(k)
            return super().__getitem__(k)

    rec = Recording(w)
    S.encode_images(rec, torch.randn(1, 3, 84, 84), config=TINY)
    assert rec.read == set(w)


def test_config_from_weights():
    assert S.config_from_weights(random_weights(TINY), n_heads=4) == TINY
    one = S.VisionConfig(n_layers=1)
    assert S.config_from_weights(random_weights(one)) == one


def test_rejects_wrong_tile_shape():
    w = random_weights(TINY)
    with pytest.raises(ValueError, match="expected tiles"):
        S.encode_images(w, torch.randn(1, 3, 84, 70), config=TINY)
    with pytest.raises(ValueError, match="expected tiles"):
        S.encode_images(w, torch.randn(1, 2, 3, 84, 84), config=TINY)


def test_tiles_are_independent_of_their_batch():
    """Row t depends only on tile t: the property that makes cross-request batching safe."""
    w = random_weights(TINY)
    px = torch.randn(6, 3, 84, 84)
    together = S.encode_images(w, px, config=TINY)
    alone = torch.cat([S.encode_images(w, px[i:i + 1], config=TINY) for i in range(6)])
    assert torch.allclose(together, alone, atol=1e-5)
    shuffled = S.encode_images(w, px.flip(0), config=TINY).flip(0)
    assert torch.allclose(together, shuffled, atol=1e-5)


def test_pixels_are_cast_to_the_weights_format():
    w = random_weights(TINY, dtype=torch.float64)
    out = S.encode_images(w, torch.randn(1, 3, 84, 84), config=TINY)
    assert out.dtype == torch.float64
    ref = S.encode_images(random_weights(TINY), torch.randn(1, 3, 84, 84), config=TINY)
    assert ref.dtype == torch.float32


def test_default_position_ids_are_zero_to_n():
    w = random_weights(TINY)
    px = torch.randn(2, 3, 84, 84)
    a = S.encode_images(w, px, config=TINY)
    b = S.encode_images(w, px, config=TINY, position_ids=torch.arange(36))
    assert torch.equal(a, b)
    c = S.encode_images(w, px, config=TINY, position_ids=torch.arange(36).flip(0))
    assert not torch.allclose(a, c)
    with pytest.raises(ValueError, match="position_ids"):
        S.encode_images(w, px, config=TINY, position_ids=torch.arange(35))


# --------------------------------------------------------------------------- #
# pixel shuffle ordering
# --------------------------------------------------------------------------- #

def shuffle_by_loops(x: torch.Tensor, scale: int) -> torch.Tensor:
    """Independent reference: build each output vector by naming its patches."""
    batch, seq, dim = x.shape
    side = int(seq ** 0.5)
    out_side = side // scale
    out = torch.empty(batch, out_side * out_side, dim * scale * scale)
    for b in range(batch):
        for i in range(out_side):
            for j in range(out_side):
                parts = []
                for di in range(scale):
                    for dj in range(scale):
                        row, col = i * scale + di, j * scale + dj
                        parts.append(x[b, row * side + col])
                out[b, i * out_side + j] = torch.cat(parts)
    return out


@pytest.mark.parametrize(("side", "scale"), [(6, 3), (27, 3), (4, 2), (8, 4), (3, 3), (5, 1)])
def test_pixel_shuffle_matches_the_loop_reference(side, scale):
    x = torch.randn(2, side * side, 7)
    got = S.pixel_shuffle(x, scale)
    assert got.shape == (2, (side // scale) ** 2, 7 * scale * scale)
    assert torch.equal(got, shuffle_by_loops(x, scale))


def test_pixel_shuffle_on_labelled_patches():
    """Patch p carries the value p, so the output spells out which patches merged."""
    x = torch.arange(36, dtype=torch.float32).reshape(1, 36, 1)
    got = S.pixel_shuffle(x, 3)[0]
    assert got[0].tolist() == [0, 1, 2, 6, 7, 8, 12, 13, 14]
    assert got[1].tolist() == [3, 4, 5, 9, 10, 11, 15, 16, 17]
    assert got[2].tolist() == [18, 19, 20, 24, 25, 26, 30, 31, 32]
    assert got[3].tolist() == [21, 22, 23, 27, 28, 29, 33, 34, 35]


def test_pixel_shuffle_rejects_bad_sizes():
    with pytest.raises(ValueError):
        S.pixel_shuffle(torch.randn(1, 35, 4), 3)
    with pytest.raises(ValueError):
        S.pixel_shuffle(torch.randn(1, 64, 4), 3)


# --------------------------------------------------------------------------- #
# against Hugging Face
# --------------------------------------------------------------------------- #

def _hf():
    try:
        from transformers import SmolVLMConfig, SmolVLMForConditionalGeneration
        from transformers.models.smolvlm import modeling_smolvlm
    except Exception as e:  # noqa: BLE001 - any import failure means "not available"
        pytest.skip(f"transformers with SmolVLM classes is not importable: {type(e).__name__}: {e}")
    return SmolVLMConfig, SmolVLMForConditionalGeneration, modeling_smolvlm


def _small_hf_model(seed: int = 0):
    SmolVLMConfig, Model, _ = _hf()
    torch.manual_seed(seed)
    config = SmolVLMConfig(
        vision_config={"hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 2,
                       "num_attention_heads": 4, "image_size": 84, "patch_size": 14},
        text_config={"model_type": "llama", "hidden_size": 24, "intermediate_size": 32,
                     "num_hidden_layers": 1, "num_attention_heads": 2,
                     "num_key_value_heads": 2, "vocab_size": 64, "pad_token_id": 0,
                     "bos_token_id": 1, "eos_token_id": 2},
        scale_factor=3, image_token_id=60, pad_token_id=0,
    )
    model = Model(config).eval()
    # Default initialisation leaves biases at zero and norms at identity, which
    # would hide a missing bias or a swapped norm. Randomise everything.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "vision_model" in name or "connector" in name:
                p.add_(torch.randn_like(p) * 0.1)
    return model


@pytest.mark.parametrize("scale", [2, 3])
def test_pixel_shuffle_matches_hugging_face(scale):
    *_, mod = _hf()
    x = torch.randn(3, 36, 5)
    want = mod.SmolVLMConnector.pixel_shuffle(None, x, scale)
    assert torch.equal(S.pixel_shuffle(x, scale), want)


def test_state_dict_names_are_the_checkpoints():
    model = _small_hf_model()
    sd = model.state_dict()
    ours = {k for k in sd if k.startswith(("model.vision_model.", "model.connector."))}
    assert ours == set(S.vision_weight_names(TINY))


def test_matches_a_random_hugging_face_model():
    model = _small_hf_model()
    weights = dict(model.state_dict())
    cfg = S.config_from_weights(weights, n_heads=4)
    assert cfg == TINY

    torch.manual_seed(1)
    px = torch.randn(5, 3, 84, 84)
    with torch.inference_mode():
        got = model.get_image_features(pixel_values=px[None])
    want = got if torch.is_tensor(got) else got.pooler_output
    ours = S.encode_images(weights, px, config=cfg)
    assert ours.shape == want.shape == (5, 4, 24)
    assert (ours - want).abs().max().item() < 1e-5

    # The encoder on its own, before the connector.
    with torch.inference_mode():
        hidden = model.model.vision_model(pixel_values=px).last_hidden_state
    assert (S.encode_tiles(weights, px, config=cfg) - hidden).abs().max().item() < 1e-5


def test_hf_position_ids_reproduce_the_reference():
    """
    In fp32 the reference uses ids 0..728. `hf_position_ids` must return
    whatever the installed reference really uses in each number format, which
    in transformers 5.10 is NOT 0..728 for fp16 and bf16 (see siglip.py).
    """
    SmolVLMConfig, _, mod = _hf()
    assert torch.equal(S.hf_position_ids(torch.float32), torch.arange(729))

    vc = SmolVLMConfig(vision_config={"hidden_size": 8, "num_attention_heads": 2,
                                      "image_size": 384, "patch_size": 14}).vision_config
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        emb = mod.SmolVLMVisionEmbeddings(vc).to(dtype)
        seen = {}
        hook = emb.position_embedding.register_forward_hook(
            lambda _m, args, _out, seen=seen: seen.update(ids=args[0].clone()))
        emb(torch.zeros(1, 3, 384, 384, dtype=dtype), torch.ones(1, 27, 27, dtype=torch.bool))
        hook.remove()
        assert torch.equal(seen["ids"][0], S.hf_position_ids(dtype)), dtype
