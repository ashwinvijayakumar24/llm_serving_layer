"""
Llama checkpoint loading: single-file or sharded safetensors, optionally sliced
for one tensor-parallel rank.

WHY A SECOND LOADER (the engine has one)
----------------------------------------
`engine/loader.py:load_weights_gpu` opens exactly `model.safetensors`, which is
how the 1B checkpoint ships. Llama 3.1 8B ships as four shards plus
`model.safetensors.index.json`, so the engine cannot load it. The engine is a
pinned dependency whose published claims describe its current code, so the fix
lives here rather than there (docs/ARCHITECTURE.md §2.1: engine changes are
additive or not at all).

WHY SLICE AT READ TIME
----------------------
Under TP each rank needs 1/tp of most tensors. Loading the whole checkpoint on
every rank and slicing afterwards costs tp × 16 GB of host reads for 8B and,
done on the GPU, would not fit at all on 24 GB cards. `safe_open(...).get_slice`
reads only the rows or columns asked for.

SPLIT RULES (Megatron-style, one all-reduce after each row-parallel layer)
-------------------------------------------------------------------------
  q_proj, k_proj, v_proj   column-parallel: split OUTPUT features  (dim 0)
  gate_proj, up_proj       column-parallel: split OUTPUT features  (dim 0)
  o_proj, down_proj        row-parallel:    split INPUT features   (dim 1) -> all-reduce
  lm_head                  vocab-parallel:  split OUTPUT rows      (dim 0) -> all-gather
  embed_tokens, norms      replicated

Head-aligned: q/o split on n_heads × head_dim boundaries and k/v on
n_kv_heads × head_dim, so each rank owns whole heads and GQA groups stay
together (rank r's query heads map to rank r's KV heads).

MORE THAN ONE MODEL FAMILY
--------------------------
`serving/model/profile.py` carries what differs between families. SmolVLM2's
language model is Llama-shaped but its checkpoint (a) prefixes text tensors with
`model.text_model.`, (b) nests the config under `text_config` and omits the head
counts, (c) stores `lm_head.weight` as its own tensor that is NOT the embedding
table, and (d) is stored in fp32. The loader renames (a) to the internal names
`LlamaServing` indexes, so the weights dict has the same keys for every family;
(b) is `load_config`; (c) means the head is loaded, never aliased; (d) is the
`.to(dtype)` every tensor already goes through.

Vision encoder and connector tensors are a separate dict from a separate call
(`load_vision_weights`), under their unmodified checkpoint names. The language
model never sees them and a text-only server never reads them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from serving.model.profile import ModelProfile, detect_profile
from serving.parallel.context import ParallelContext, single_process

__all__ = [
    "load_config",
    "load_llama_weights",
    "load_vision_weights",
    "expected_local_shapes",
    "split_rule",
]


def load_config(weights_path: str | Path) -> dict[str, Any]:
    """
    The FLAT language-model config, whatever shape config.json has.

    For Llama this is config.json itself. For SmolVLM2 it is the nested
    `text_config` with the omitted head counts filled in and the top-level
    `tie_word_embeddings` carried down. Either way the result is stamped with
    `serving_profile`, so `profile_of(cfg)` recovers the profile later.
    """
    raw = json.loads((Path(weights_path) / "config.json").read_text())
    cfg = detect_profile(raw).text_config(raw)
    cfg.setdefault("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])
    return cfg


def split_rule(name: str) -> tuple[int | None, str]:
    """(dim to split or None, unit) for a parameter name. Unit names the divisibility check."""
    if name.endswith(("self_attn.q_proj.weight",)):
        return 0, "q"
    if name.endswith(("self_attn.k_proj.weight", "self_attn.v_proj.weight")):
        return 0, "kv"
    if name.endswith("self_attn.o_proj.weight"):
        return 1, "q"
    if name.endswith(("mlp.gate_proj.weight", "mlp.up_proj.weight")):
        return 0, "ff"
    if name.endswith("mlp.down_proj.weight"):
        return 1, "ff"
    if name == "lm_head.weight":
        return 0, "vocab"
    return None, "replicated"


def _units(cfg: dict[str, Any]) -> dict[str, int]:
    return {
        "q": cfg["num_attention_heads"],
        "kv": cfg["num_key_value_heads"],
        "ff": cfg["intermediate_size"],
        "vocab": cfg["vocab_size"],
    }


def _slice_bounds(name: str, full_len: int, cfg: dict[str, Any], pc: ParallelContext):
    dim, unit = split_rule(name)
    if dim is None or pc.world_size == 1:
        return None, None
    n_units = _units(cfg)[unit]
    lo, hi = pc.shard(n_units, f"{unit} ({name})")
    per_unit = full_len // n_units          # head_dim for q/kv, 1 for ff/vocab
    return dim, (lo * per_unit, hi * per_unit)


def expected_local_shapes(cfg: dict[str, Any], pc: ParallelContext) -> dict[str, tuple[int, ...]]:
    H, NH, NKV, HD = (cfg["hidden_size"], cfg["num_attention_heads"],
                      cfg["num_key_value_heads"], cfg["head_dim"])
    FF, V, NL = cfg["intermediate_size"], cfg["vocab_size"], cfg["num_hidden_layers"]
    t = pc.world_size
    shapes: dict[str, tuple[int, ...]] = {
        "model.embed_tokens.weight": (V, H),
        "model.norm.weight": (H,),
        "lm_head.weight": (V // t, H),
    }
    for i in range(NL):
        p = f"model.layers.{i}"
        shapes[f"{p}.self_attn.q_proj.weight"] = (NH * HD // t, H)
        shapes[f"{p}.self_attn.k_proj.weight"] = (NKV * HD // t, H)
        shapes[f"{p}.self_attn.v_proj.weight"] = (NKV * HD // t, H)
        shapes[f"{p}.self_attn.o_proj.weight"] = (H, NH * HD // t)
        shapes[f"{p}.mlp.gate_proj.weight"] = (FF // t, H)
        shapes[f"{p}.mlp.up_proj.weight"] = (FF // t, H)
        shapes[f"{p}.mlp.down_proj.weight"] = (H, FF // t)
        shapes[f"{p}.input_layernorm.weight"] = (H,)
        shapes[f"{p}.post_attention_layernorm.weight"] = (H,)
    return shapes


def _shard_files(root: Path) -> dict[str, Path]:
    """tensor name -> file holding it."""
    index = root / "model.safetensors.index.json"
    if index.exists():
        wmap = json.loads(index.read_text())["weight_map"]
        return {k: root / v for k, v in wmap.items()}
    single = root / "model.safetensors"
    if not single.exists():
        raise FileNotFoundError(f"no model.safetensors or index.json under {root}")
    from safetensors import safe_open

    with safe_open(str(single), framework="pt") as f:
        return {k: single for k in f.keys()}


def load_llama_weights(
    weights_path: str | Path,
    cfg: dict[str, Any] | None = None,
    *,
    device: str | torch.device = "cuda:0",
    dtype: torch.dtype = torch.float16,
    parallel: ParallelContext | None = None,
) -> dict[str, torch.Tensor]:
    """
    Load this rank's share of a Llama checkpoint as `dtype` tensors on `device`.

    Every tensor is checked against `expected_local_shapes` — a wrong slice is
    a fluent-wrong-output bug, so shape agreement is asserted, not assumed.

    Keys of the returned dict are the INTERNAL names (`model.embed_tokens.weight`,
    `model.layers.N...`, `model.norm.weight`, `lm_head.weight`) for every model
    family; the profile maps the checkpoint's own names onto them.
    """
    from safetensors import safe_open

    root = Path(weights_path)
    cfg = cfg or load_config(root)
    pc = parallel or single_process()
    profile = detect_profile(cfg)
    files = _shard_files(root)
    want = expected_local_shapes(cfg, pc)
    # A profile that says "untied" outranks the config flag: aliasing the
    # embedding table as the head of a model that has its own is fluent garbage.
    tied = bool(cfg.get("tie_word_embeddings", False)) and profile.lm_head_tied is not False

    # file -> [(checkpoint name, internal name)]
    by_file: dict[Path, list[tuple[str, str]]] = {}
    for ckpt_name, fpath in files.items():
        name = profile.internal_name(ckpt_name)
        if name in want:
            by_file.setdefault(fpath, []).append((ckpt_name, name))

    weights: dict[str, torch.Tensor] = {}
    for fpath, names in by_file.items():
        with safe_open(str(fpath), framework="pt") as f:
            for ckpt_name, name in names:
                sl = f.get_slice(ckpt_name)
                full = sl.get_shape()
                split_dim = split_rule(name)[0]
                dim, bounds = _slice_bounds(
                    name, full[split_dim] if split_dim is not None else 0, cfg, pc
                )
                if dim is None:
                    t = sl[:]
                elif dim == 0:
                    t = sl[bounds[0]:bounds[1]]
                else:
                    t = sl[:, bounds[0]:bounds[1]]
                weights[name] = t.to(dtype=dtype).to(device)

    if "lm_head.weight" not in weights:
        if not tied:
            raise ValueError(
                "lm_head.weight missing and the output head is not tied "
                f"(profile {profile.name!r}, tie_word_embeddings="
                f"{cfg.get('tie_word_embeddings', False)})"
            )
        emb = weights["model.embed_tokens.weight"]
        if pc.world_size == 1:
            weights["lm_head.weight"] = emb       # alias, as the engine does
        else:
            lo, hi = pc.shard(cfg["vocab_size"], "vocab (tied lm_head)")
            weights["lm_head.weight"] = emb[lo:hi].clone()

    missing = sorted(set(want) - set(weights))
    if missing:
        named = [profile.checkpoint_name(n) for n in missing[:3]]
        raise ValueError(f"checkpoint is missing {len(missing)} tensors, e.g. {named}")
    for name, shape in want.items():
        got = tuple(weights[name].shape)
        if got != shape:
            raise ValueError(f"{name}: loaded {got}, expected {shape} for tp={pc.world_size}")
    return weights


def load_vision_weights(
    weights_path: str | Path,
    *,
    device: str | torch.device = "cuda:0",
    dtype: torch.dtype = torch.float16,
    profile: ModelProfile | None = None,
) -> dict[str, torch.Tensor]:
    """
    The vision encoder's and connector's tensors as `dtype` on `device`.

    Keys are the checkpoint's OWN names, unmodified (`model.vision_model....`,
    `model.connector....`): `serving/model/siglip.py` indexes them directly, and
    keeping the prefixes means this dict can never be mistaken for, or merged
    into, the language model's. Whole tensors on every rank — the image path is
    not tensor-parallel.

    `dtype` is a parameter rather than fp16 because the plan's fallback for an
    fp16 overflow in the encoder is to run it in fp32.
    """
    from safetensors import safe_open

    root = Path(weights_path)
    if profile is None:
        profile = detect_profile(json.loads((root / "config.json").read_text()))
    if not (profile.has_vision or profile.has_connector):
        raise ValueError(f"profile {profile.name!r} has no vision encoder or connector")

    by_file: dict[Path, list[str]] = {}
    for name, fpath in _shard_files(root).items():
        if profile.is_vision_tensor(name):
            by_file.setdefault(fpath, []).append(name)

    weights: dict[str, torch.Tensor] = {}
    for fpath, names in by_file.items():
        with safe_open(str(fpath), framework="pt") as f:
            for name in names:
                weights[name] = f.get_tensor(name).to(dtype=dtype).to(device)

    for what, prefix in (("vision encoder", profile.vision_prefix),
                         ("connector", profile.connector_prefix)):
        if prefix is not None and not any(n.startswith(prefix) for n in weights):
            raise ValueError(f"checkpoint has no {what} tensors under {prefix!r}")
    return weights
