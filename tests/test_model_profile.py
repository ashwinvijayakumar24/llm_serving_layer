"""
Model profiles on CPU: one loader and one forward pass for two checkpoint shapes.

Two tiny random checkpoints are written with safetensors:

  Llama-shaped     flat config, `model.<x>` names, fp16, head TIED to the
                   embedding table (no `lm_head.weight` in the file).
  SmolVLM2-shaped  config nested under `text_config` with the head counts
                   omitted, `model.text_model.<x>` names, fp32, its OWN
                   `lm_head.weight`, plus vision-encoder and connector tensors.

What is proved: the profile is detected from config.json, both load into the
SAME internal key set, the untied head is loaded rather than aliased, fp32 is
cast to the serving dtype, vision tensors stay out of the language model's dict,
and stop ids reach the generation loop and the scheduler from the profile.

    python3 -m pytest tests/test_model_profile.py -q
"""

from __future__ import annotations

import json

import pytest
import torch
from safetensors.torch import save_file

from serving.backends.paged_torch import PagedTorchBackend
from serving.engine_iface import runner
from serving.engine_iface.batch import ScheduledSeq, build_batch_meta, build_token_tensor
from serving.memory.allocator import BlockAllocator
from serving.memory.block_table import SequenceBlocks
from serving.model.llama import LlamaServing
from serving.model.loader import (
    expected_local_shapes,
    load_config,
    load_llama_weights,
    load_vision_weights,
)
from serving.model.profile import (
    LLAMA3,
    LLAMA3_STOP_IDS,
    PROFILE_KEY,
    SMOLVLM2,
    detect_profile,
    load_profile,
    profile_of,
    stop_ids_of,
)
from serving.parallel.context import ParallelContext, single_process
from serving.scheduler import scheduler as sched_mod
from serving.scheduler.scheduler import Request, RequestState, Scheduler, SchedulerConfig

BLOCK = 4

LLAMA_CFG = {
    "model_type": "llama",
    "hidden_size": 64,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_hidden_layers": 2,
    "intermediate_size": 128,
    "vocab_size": 256,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "max_position_embeddings": 256,
    "tie_word_embeddings": True,
}

# What the real SmolVLM2 config.json looks like, shrunk: no num_attention_heads
# and no num_key_value_heads inside text_config, tie flag at the top level.
SMOL_TEXT_CFG = {
    "model_type": "llama",
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "intermediate_size": 128,
    "vocab_size": 256,
    "rms_norm_eps": 1e-5,
    "rope_theta": 130000,
    "max_position_embeddings": 256,
}
SMOL_CFG = {
    "model_type": "smolvlm",
    "image_token_id": 49190,
    "tie_word_embeddings": False,
    "scale_factor": 3,
    "text_config": SMOL_TEXT_CFG,
    "vision_config": {"model_type": "smolvlm_vision", "hidden_size": 16},
}
SMOL_HEADS = 32                     # the filled-in default; head_dim = 64 / 32 = 2

VISION_TENSORS = {
    "model.vision_model.embeddings.patch_embedding.weight": (16, 3, 2, 2),
    "model.vision_model.embeddings.position_embedding.weight": (9, 16),
    "model.vision_model.encoder.layers.0.self_attn.q_proj.weight": (16, 16),
    "model.vision_model.post_layernorm.weight": (16,),
    "model.connector.modality_projection.proj.weight": (64, 144),
}


def _text_tensors(cfg: dict, n_heads: int, n_kv: int, dtype, *, head: bool, seed: int = 0):
    """Internal-name tensors for a tiny Llama-shaped language model."""
    g = torch.Generator().manual_seed(seed)
    H, FF, V = cfg["hidden_size"], cfg["intermediate_size"], cfg["vocab_size"]
    HD = H // n_heads

    def r(*shape, scale=0.08):
        return (torch.randn(*shape, generator=g) * scale).to(dtype)

    t = {"model.embed_tokens.weight": r(V, H, scale=0.5),
         "model.norm.weight": 1 + r(H, scale=0.05)}
    if head:
        t["lm_head.weight"] = r(V, H)
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}"
        t[f"{p}.self_attn.q_proj.weight"] = r(n_heads * HD, H)
        t[f"{p}.self_attn.k_proj.weight"] = r(n_kv * HD, H)
        t[f"{p}.self_attn.v_proj.weight"] = r(n_kv * HD, H)
        t[f"{p}.self_attn.o_proj.weight"] = r(H, n_heads * HD)
        t[f"{p}.mlp.gate_proj.weight"] = r(FF, H)
        t[f"{p}.mlp.up_proj.weight"] = r(FF, H)
        t[f"{p}.mlp.down_proj.weight"] = r(H, FF)
        t[f"{p}.input_layernorm.weight"] = 1 + r(H, scale=0.05)
        t[f"{p}.post_attention_layernorm.weight"] = 1 + r(H, scale=0.05)
    return t


def _to_smol_names(internal: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {(n if n == "lm_head.weight" else "model.text_model." + n[len("model."):]): t
            for n, t in internal.items()}


@pytest.fixture(scope="module")
def llama_ckpt(tmp_path_factory):
    root = tmp_path_factory.mktemp("tiny_llama_tied")
    full = _text_tensors(LLAMA_CFG, 4, 2, torch.float16, head=False)
    save_file(full, str(root / "model.safetensors"))
    (root / "config.json").write_text(json.dumps(LLAMA_CFG))
    return root, full


@pytest.fixture(scope="module")
def smol_ckpt(tmp_path_factory):
    """Two shards + index, text and vision tensors interleaved, all fp32."""
    root = tmp_path_factory.mktemp("tiny_smolvlm2")
    internal = _text_tensors(SMOL_TEXT_CFG, SMOL_HEADS, SMOL_HEADS, torch.float32, head=True)
    g = torch.Generator().manual_seed(7)
    vision = {n: torch.randn(*shape, generator=g) for n, shape in VISION_TENSORS.items()}
    on_disk = {**_to_smol_names(internal), **vision}
    names = sorted(on_disk)
    shards = {"model-00001-of-00002.safetensors": names[::2],
              "model-00002-of-00002.safetensors": names[1::2]}
    wmap = {}
    for fname, ns in shards.items():
        save_file({n: on_disk[n].contiguous() for n in ns}, str(root / fname))
        wmap.update({n: fname for n in ns})
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}))
    (root / "config.json").write_text(json.dumps(SMOL_CFG))
    return root, internal, vision


# ---------------------------------------------------------------------------
# the profile itself
# ---------------------------------------------------------------------------


def test_llama_stop_ids_agree_with_every_hard_coded_copy():
    assert LLAMA3.stop_ids == LLAMA3_STOP_IDS == frozenset({128001, 128008, 128009})
    assert set(runner.EOS_IDS) == set(LLAMA3_STOP_IDS)
    assert set(sched_mod.EOS_IDS) == set(LLAMA3_STOP_IDS)
    assert SchedulerConfig().stop_ids == LLAMA3_STOP_IDS


def test_smolvlm2_profile_facts():
    p = SMOLVLM2
    assert p.stop_ids == frozenset({49279})
    assert p.image_token_id == 49190
    assert p.text_prefix == "model.text_model."
    assert p.lm_head_tied is False
    assert p.text_config_key == "text_config"
    assert (p.vision_prefix, p.connector_prefix) == ("model.vision_model.", "model.connector.")
    assert p.has_vision and p.has_connector and p.is_multimodal
    assert dict(p.config_defaults) == {
        "num_attention_heads": 32, "num_key_value_heads": 32, "hidden_size": 2048,
        "num_hidden_layers": 24, "intermediate_size": 8192, "vocab_size": 49280,
        "rope_theta": 130000.0, "rms_norm_eps": 1e-5, "max_position_embeddings": 8192,
    }


def test_llama_profile_has_no_image_path():
    assert LLAMA3.text_prefix == "model."
    assert LLAMA3.lm_head_tied is None, "Llama trusts config.json for tying"
    assert not (LLAMA3.has_vision or LLAMA3.has_connector or LLAMA3.is_multimodal)
    assert LLAMA3.image_token_id is None


def test_detection_from_raw_config():
    assert detect_profile(LLAMA_CFG) is LLAMA3
    assert detect_profile(SMOL_CFG) is SMOLVLM2
    # Either signal alone is enough: the model type, or the nested pair.
    assert detect_profile({"model_type": "smolvlm", "text_config": {}}) is SMOLVLM2
    assert detect_profile({"text_config": {}, "vision_config": {}}) is SMOLVLM2
    # A hand-written dict with no model_type (every older test) is Llama.
    assert detect_profile({"hidden_size": 64}) is LLAMA3
    assert profile_of(None) is LLAMA3
    assert stop_ids_of(None) == LLAMA3_STOP_IDS


def test_detection_from_a_stamped_flat_config(llama_ckpt, smol_ckpt):
    assert load_profile(llama_ckpt[0]) is LLAMA3
    assert load_profile(smol_ckpt[0]) is SMOLVLM2
    cfg = load_config(smol_ckpt[0])
    # The flat config no longer has text_config / vision_config; the stamp is
    # what keeps it from being re-detected as Llama.
    assert "text_config" not in cfg and cfg[PROFILE_KEY] == "smolvlm2"
    assert profile_of(cfg) is SMOLVLM2
    assert stop_ids_of(cfg) == {49279}
    assert profile_of(load_config(llama_ckpt[0])) is LLAMA3
    json.dumps(cfg)                                   # still plain data
    with pytest.raises(ValueError, match="unknown serving_profile"):
        detect_profile({PROFILE_KEY: "nope"})


def test_name_translation_round_trips():
    for p in (LLAMA3, SMOLVLM2):
        for internal in ("model.embed_tokens.weight", "model.norm.weight",
                         "model.layers.3.mlp.up_proj.weight", "lm_head.weight"):
            assert p.internal_name(p.checkpoint_name(internal)) == internal
    assert SMOLVLM2.checkpoint_name("model.norm.weight") == "model.text_model.norm.weight"
    assert LLAMA3.checkpoint_name("model.norm.weight") == "model.norm.weight"
    for n in VISION_TENSORS:
        assert SMOLVLM2.internal_name(n) is None
        assert SMOLVLM2.is_vision_tensor(n)
        assert not LLAMA3.is_vision_tensor(n)
    assert not SMOLVLM2.is_vision_tensor("model.text_model.norm.weight")
    assert not SMOLVLM2.is_vision_tensor("lm_head.weight")


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


def test_llama_config_is_unchanged_apart_from_the_stamp(llama_ckpt):
    cfg = load_config(llama_ckpt[0])
    assert {k: v for k, v in cfg.items() if k not in (PROFILE_KEY, "head_dim")} == LLAMA_CFG
    assert cfg["head_dim"] == 16
    assert cfg["tie_word_embeddings"] is True


def test_smolvlm2_config_is_flattened_and_defaults_filled(smol_ckpt):
    cfg = load_config(smol_ckpt[0])
    assert cfg["num_attention_heads"] == 32 and cfg["num_key_value_heads"] == 32
    assert cfg["head_dim"] == 2
    assert cfg["tie_word_embeddings"] is False
    # Present values are never overridden by the 2.2B defaults.
    assert cfg["hidden_size"] == 64 and cfg["num_hidden_layers"] == 2
    assert cfg["intermediate_size"] == 128 and cfg["vocab_size"] == 256
    assert cfg["rope_theta"] == 130000 and cfg["rms_norm_eps"] == 1e-5


def test_real_smolvlm2_defaults_from_an_empty_text_config():
    cfg = SMOLVLM2.text_config({"model_type": "smolvlm", "text_config": {}, "vision_config": {}})
    want = {"hidden_size": 2048, "num_hidden_layers": 24, "num_attention_heads": 32,
            "num_key_value_heads": 32, "intermediate_size": 8192, "vocab_size": 49280,
            "rope_theta": 130000.0, "rms_norm_eps": 1e-5, "max_position_embeddings": 8192,
            "tie_word_embeddings": False}
    assert {k: cfg[k] for k in want} == want


def test_untied_profile_overrides_a_tied_flag_and_kv_heads_follow_heads():
    raw = {"model_type": "smolvlm", "tie_word_embeddings": True, "vision_config": {},
           "text_config": {"num_attention_heads": 8, "tie_word_embeddings": True}}
    cfg = SMOLVLM2.text_config(raw)
    assert cfg["tie_word_embeddings"] is False
    assert cfg["num_attention_heads"] == 8
    assert cfg["num_key_value_heads"] == 8, "defaults to the head count, not to 32"


def test_nested_profile_rejects_a_flat_config():
    with pytest.raises(KeyError, match="text_config"):
        SMOLVLM2.text_config({"model_type": "smolvlm", "hidden_size": 64})


# ---------------------------------------------------------------------------
# weights
# ---------------------------------------------------------------------------


def test_llama_tied_head_is_aliased(llama_ckpt):
    root, full = llama_ckpt
    w = load_llama_weights(root, device="cpu")
    assert w["lm_head.weight"] is w["model.embed_tokens.weight"]
    assert set(w) == set(full) | {"lm_head.weight"}
    for n, t in full.items():
        assert torch.equal(w[n], t)


def test_smolvlm2_loads_into_the_same_internal_keys(llama_ckpt, smol_ckpt):
    root, internal, _ = smol_ckpt
    cfg = load_config(root)
    w = load_llama_weights(root, cfg, device="cpu")
    assert set(w) == set(internal) == set(expected_local_shapes(cfg, single_process()))
    assert set(w) == set(load_llama_weights(llama_ckpt[0], device="cpu")), \
        "both families must expose identical keys to LlamaServing"
    assert not any("text_model" in n or "vision" in n or "connector" in n for n in w)


def test_smolvlm2_fp32_checkpoint_is_cast_to_the_serving_dtype(smol_ckpt):
    root, internal, _ = smol_ckpt
    w = load_llama_weights(root, device="cpu")
    assert {t.dtype for t in w.values()} == {torch.float16}
    for n, t in internal.items():
        assert t.dtype == torch.float32
        assert torch.equal(w[n], t.to(torch.float16)), n
    w32 = load_llama_weights(root, device="cpu", dtype=torch.float32)
    assert all(torch.equal(w32[n], t) for n, t in internal.items())


def test_smolvlm2_head_is_loaded_not_aliased(smol_ckpt):
    root, internal, _ = smol_ckpt
    w = load_llama_weights(root, device="cpu")
    head, emb = w["lm_head.weight"], w["model.embed_tokens.weight"]
    assert head is not emb
    assert head.data_ptr() != emb.data_ptr()
    assert not torch.equal(head, emb)
    assert torch.equal(head, internal["lm_head.weight"].to(torch.float16))


def test_smolvlm2_missing_head_raises_even_if_config_claims_tied(tmp_path):
    internal = _text_tensors(SMOL_TEXT_CFG, SMOL_HEADS, SMOL_HEADS, torch.float32, head=False)
    save_file(_to_smol_names(internal), str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({**SMOL_CFG, "tie_word_embeddings": True}))
    with pytest.raises(ValueError, match="lm_head.weight missing"):
        load_llama_weights(tmp_path, device="cpu")


def test_missing_tensor_error_names_the_checkpoint_tensor(tmp_path):
    internal = _text_tensors(SMOL_TEXT_CFG, SMOL_HEADS, SMOL_HEADS, torch.float32, head=True)
    del internal["model.norm.weight"]
    save_file(_to_smol_names(internal), str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps(SMOL_CFG))
    with pytest.raises(ValueError, match=r"model\.text_model\.norm\.weight"):
        load_llama_weights(tmp_path, device="cpu")


def test_llama_names_in_a_smolvlm2_checkpoint_are_not_accepted(tmp_path):
    """A wrong prefix must fail loudly, not load a different model's tensors."""
    internal = _text_tensors(SMOL_TEXT_CFG, SMOL_HEADS, SMOL_HEADS, torch.float32, head=True)
    save_file(internal, str(tmp_path / "model.safetensors"))       # `model.<x>` names
    (tmp_path / "config.json").write_text(json.dumps(SMOL_CFG))
    with pytest.raises(ValueError, match="missing"):
        load_llama_weights(tmp_path, device="cpu")


def test_smolvlm2_tensor_parallel_shards_reassemble(smol_ckpt):
    root, internal, _ = smol_ckpt
    parts = [load_llama_weights(root, device="cpu", dtype=torch.float32,
                                parallel=ParallelContext(rank=r, world_size=2))
             for r in range(2)]
    for name, dim in (("lm_head.weight", 0), ("model.layers.1.self_attn.k_proj.weight", 0),
                      ("model.layers.0.self_attn.o_proj.weight", 1),
                      ("model.layers.1.mlp.down_proj.weight", 1)):
        assert torch.equal(torch.cat([p[name] for p in parts], dim=dim), internal[name]), name
    assert torch.equal(parts[1]["model.embed_tokens.weight"],
                       internal["model.embed_tokens.weight"])


# ---------------------------------------------------------------------------
# vision and connector tensors
# ---------------------------------------------------------------------------


def test_vision_weights_keep_checkpoint_names_and_are_cast(smol_ckpt):
    root, _, vision = smol_ckpt
    v = load_vision_weights(root, device="cpu")
    assert set(v) == set(vision)
    assert all(n.startswith(("model.vision_model.", "model.connector.")) for n in v)
    for n, t in vision.items():
        assert v[n].dtype == torch.float16
        assert v[n].shape == t.shape
        assert torch.equal(v[n], t.to(torch.float16))
    v32 = load_vision_weights(root, device="cpu", dtype=torch.float32, profile=SMOLVLM2)
    assert all(torch.equal(v32[n], t) for n, t in vision.items())


def test_vision_and_text_dicts_are_disjoint(smol_ckpt):
    root = smol_ckpt[0]
    assert not set(load_vision_weights(root, device="cpu")) & set(
        load_llama_weights(root, device="cpu"))


def test_vision_weights_refused_for_a_text_only_model(llama_ckpt):
    with pytest.raises(ValueError, match="no vision encoder"):
        load_vision_weights(llama_ckpt[0], device="cpu")


def test_vision_weights_missing_from_a_smolvlm2_checkpoint_raise(tmp_path):
    internal = _text_tensors(SMOL_TEXT_CFG, SMOL_HEADS, SMOL_HEADS, torch.float32, head=True)
    save_file(_to_smol_names(internal), str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps(SMOL_CFG))
    with pytest.raises(ValueError, match="no vision encoder tensors"):
        load_vision_weights(tmp_path, device="cpu")


# ---------------------------------------------------------------------------
# forward pass and stop ids
# ---------------------------------------------------------------------------

PROMPTS = [[5, 17, 42, 9, 100, 3, 77], [250, 1, 2]]


def _step_logits(model, cfg, steps: int = 4) -> list[torch.Tensor]:
    alloc = BlockAllocator(num_blocks=64, block_size=BLOCK)
    backend = PagedTorchBackend(
        num_layers=cfg["num_hidden_layers"], num_blocks=64, block_size=BLOCK,
        n_kv_heads=cfg["num_key_value_heads"], n_heads=cfg["num_attention_heads"],
        head_dim=cfg["head_dim"], device="cpu", dtype=torch.float16)
    seqs = [SequenceBlocks(alloc, seq_id=i) for i in range(len(PROMPTS))]
    new, out = [list(p) for p in PROMPTS], []
    for _ in range(steps):
        sched = []
        for s, ids in zip(seqs, new, strict=True):
            s.append(len(ids))
            sched.append(ScheduledSeq(blocks=s, new_token_ids=ids))
        meta = build_batch_meta(sched, device="cpu", page_size=BLOCK)
        logits = model.forward_varlen(build_token_tensor(sched, device="cpu"), meta, backend)
        out.append(logits.float().clone())
        new = [[int(t)] for t in torch.argmax(logits, dim=-1).tolist()]
    return out


def test_smolvlm2_forward_equals_the_same_weights_in_llama_layout(smol_ckpt, tmp_path):
    """
    The prefix and the nested config are the ONLY differences: the same tensors
    saved under Llama names with a flat config give bit-identical logits. And
    the untied head matters: swapping in the embedding table changes them.
    """
    root, internal, _ = smol_ckpt
    cfg = load_config(root)
    smol = LlamaServing(load_llama_weights(root, cfg, device="cpu"), cfg, device="cpu")
    assert smol.profile is SMOLVLM2 and smol.stop_ids == {49279}

    flat = {**SMOL_TEXT_CFG, "num_attention_heads": SMOL_HEADS,
            "num_key_value_heads": SMOL_HEADS, "tie_word_embeddings": False}
    save_file(internal, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps(flat))
    lcfg = load_config(tmp_path)
    llama = LlamaServing(load_llama_weights(tmp_path, lcfg, device="cpu"), lcfg, device="cpu")
    assert llama.profile is LLAMA3 and llama.stop_ids == LLAMA3_STOP_IDS

    a, b = _step_logits(smol, cfg), _step_logits(llama, lcfg)
    assert a[0].shape == (len(PROMPTS), SMOL_TEXT_CFG["vocab_size"])
    for x, y in zip(a, b, strict=True):
        assert torch.isfinite(x).all()
        assert torch.equal(x, y)

    aliased = dict(smol.weights)
    aliased["lm_head.weight"] = aliased["model.embed_tokens.weight"]
    wrong = _step_logits(LlamaServing(aliased, cfg, device="cpu"), cfg, steps=1)
    assert not torch.equal(wrong[0], a[0])


class _ScriptedModel:
    """Emits a fixed token sequence through the real paged generation loop."""

    device = torch.device("cpu")

    def __init__(self, script: list[int], vocab: int, stop_ids=None):
        self.script, self.vocab, self.calls = script, vocab, 0
        if stop_ids is not None:
            self.stop_ids = stop_ids

    def forward_varlen(self, token_ids, meta, backend):
        logits = torch.zeros(1, self.vocab)
        logits[0, self.script[self.calls]] = 1.0
        self.calls += 1
        return logits


def _generate(model, **kw) -> list[int]:
    alloc = BlockAllocator(num_blocks=64, block_size=BLOCK)
    out = list(runner.paged_generate(model, None, alloc, [1, 2, 3], runner.greedy_device,
                                     max_tokens=6, **kw))
    assert alloc.num_free == alloc.num_blocks, "blocks leaked"
    return out


def test_paged_generate_stops_on_the_models_own_stop_ids():
    script, vocab = [7, 9, 49279, 11, 12, 13], 49280
    assert _generate(_ScriptedModel(script, vocab, stop_ids=SMOLVLM2.stop_ids)) == [7, 9, 49279]
    # A model with no profile keeps the Llama default, so 49279 is ordinary.
    assert _generate(_ScriptedModel(script, vocab)) == script
    # An explicit argument wins over the model's.
    assert _generate(_ScriptedModel(script, vocab, stop_ids=SMOLVLM2.stop_ids),
                     stop_ids={9}) == [7, 9]


def test_paged_generate_default_is_still_llama():
    script, vocab = [7, 128009, 11, 12, 13, 14], 128256
    assert _generate(_ScriptedModel(script, vocab)) == [7, 128009]
    # A Llama stop id is an ordinary token to SmolVLM2's profile.
    assert _generate(_ScriptedModel(script, vocab, stop_ids=SMOLVLM2.stop_ids)) == script


def _apply_one(cfg: SchedulerConfig, token: int, **req_kw) -> Request:
    s = Scheduler(None, None, BlockAllocator(128, 16), cfg)
    r = Request(request_id="a", prompt_ids=[1, 2], max_tokens=64, **req_kw)
    r.prefill_pos = 2
    s._apply(r, 1, token)
    return r


def test_scheduler_stop_ids_come_from_its_config():
    smol = SchedulerConfig(stop_ids=SMOLVLM2.stop_ids)
    assert _apply_one(smol, 49279).state == RequestState.FINISHED
    assert _apply_one(smol, 128009).state != RequestState.FINISHED
    assert _apply_one(smol, 49279, ignore_eos=True).state != RequestState.FINISHED
    # Default config: today's Llama behaviour, unchanged.
    assert _apply_one(SchedulerConfig(), 128009).state == RequestState.FINISHED
    assert _apply_one(SchedulerConfig(), 49279).state != RequestState.FINISHED
