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
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from serving.parallel.context import ParallelContext, single_process

__all__ = ["load_config", "load_llama_weights", "expected_local_shapes", "split_rule"]


def load_config(weights_path: str | Path) -> dict[str, Any]:
    cfg = json.loads((Path(weights_path) / "config.json").read_text())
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
    """
    from safetensors import safe_open

    root = Path(weights_path)
    cfg = cfg or load_config(root)
    pc = parallel or single_process()
    files = _shard_files(root)
    want = expected_local_shapes(cfg, pc)
    tied = bool(cfg.get("tie_word_embeddings", False))

    by_file: dict[Path, list[str]] = {}
    for name, fpath in files.items():
        if name in want:
            by_file.setdefault(fpath, []).append(name)

    weights: dict[str, torch.Tensor] = {}
    for fpath, names in by_file.items():
        with safe_open(str(fpath), framework="pt") as f:
            for name in names:
                sl = f.get_slice(name)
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
            raise ValueError("lm_head.weight missing and tie_word_embeddings is false")
        emb = weights["model.embed_tokens.weight"]
        if pc.world_size == 1:
            weights["lm_head.weight"] = emb       # alias, as the engine does
        else:
            lo, hi = pc.shard(cfg["vocab_size"], "vocab (tied lm_head)")
            weights["lm_head.weight"] = emb[lo:hi].clone()

    missing = sorted(set(want) - set(weights))
    if missing:
        raise ValueError(f"checkpoint is missing {len(missing)} tensors, e.g. {missing[:3]}")
    for name, shape in want.items():
        got = tuple(weights[name].shape)
        if got != shape:
            raise ValueError(f"{name}: loaded {got}, expected {shape} for tp={pc.world_size}")
    return weights
