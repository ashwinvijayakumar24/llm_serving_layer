"""
LlamaServing: the engine's varlen forward pass, made tensor-parallel.

At tp=1 this is the SAME sequence of operations as
`engine/model_gpu.py:LlamaModelGPU.forward_varlen`, calling the same engine
component functions with the same arguments — so it is bit-identical to it,
which `tests/test_llama_serving.py` asserts. At tp>1 it differs in exactly three
places, each one line:

  1. attention runs over this rank's heads only (n_heads/tp, n_kv_heads/tp),
     because q/k/v_proj are column-sharded by whole heads;
  2. the attention output (after the row-sharded o_proj) is all-reduced;
  3. the FFN output (after the row-sharded down_proj) is all-reduced;

plus one all-gather of the vocab-sharded logits at the end. Everything else —
embedding, RMSNorm, RoPE, residuals — runs replicated on every rank.

The KV backend on each rank is constructed with the LOCAL head counts, so each
rank's pool holds n_kv_heads/tp heads per block. Block ids are identical across
ranks (one allocator, on rank 0), which is why no KV bookkeeping changes for TP.
"""

from __future__ import annotations

from typing import Any

import torch
from engine.components_gpu import (
    gqa_attention_gpu,
    precompute_rope_tables_gpu,
    rms_norm_gpu,
    swiglu_ffn_gpu,
)

from serving.model.profile import profile_of
from serving.parallel.context import ParallelContext, single_process

__all__ = ["LlamaServing"]


class LlamaServing:
    def __init__(
        self,
        weights: dict[str, torch.Tensor],
        config: dict[str, Any],
        device: str | torch.device = "cuda:0",
        parallel: ParallelContext | None = None,
    ):
        self.weights = weights
        self.config = config
        self.device = torch.device(device)
        self.parallel = parallel or single_process()
        t = self.parallel.world_size
        # Per-model facts (serving/model/profile.py). The stop ids are read
        # from here by the generation loop and the server wiring. Nothing in
        # the forward pass depends on the profile: the loader has already
        # renamed tensors and loaded an untied head as its own tensor.
        self.profile = profile_of(config)
        self.stop_ids = self.profile.stop_ids

        self.n_heads_total = config["num_attention_heads"]
        self.n_kv_total = config["num_key_value_heads"]
        self.parallel.shard(self.n_heads_total, "num_attention_heads")
        self.parallel.shard(self.n_kv_total, "num_key_value_heads")
        self.n_heads = self.n_heads_total // t
        self.n_kv = self.n_kv_total // t
        self.head_dim = config["head_dim"]
        self.n_layers = config["num_hidden_layers"]
        self.eps = config["rms_norm_eps"]

        self.cos, self.sin = precompute_rope_tables_gpu(
            max_seq=config["max_position_embeddings"],
            head_dim=config["head_dim"],
            theta=config["rope_theta"],
            rope_scaling=config.get("rope_scaling"),
            device=str(self.device),
        )

    def weight_bytes(self) -> int:
        uniq = {id(v): v for v in self.weights.values() if torch.is_tensor(v)}
        return sum(t.numel() * t.element_size() for t in uniq.values())

    def forward_varlen(
        self,
        token_ids: torch.Tensor,
        meta,
        backend,
        embed_rows: torch.Tensor | None = None,
        embed_values: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        (tokens,) ids + BatchMeta -> (n_seqs, vocab) logits on device. See module doc.

        `embed_rows` / `embed_values` are the image path (embedding splicing):
        after the lookup, row `embed_rows[i]` of the embeddings is overwritten
        with `embed_values[i]`. Nothing else in the forward pass changes, which
        is why an image costs prompt positions and not extra layers. Both None
        (every text-only step) leaves the pass exactly as it was.
        """
        w = self.weights
        pc = self.parallel

        x = w["model.embed_tokens.weight"][token_ids]        # (tokens, hidden)
        if embed_rows is not None:
            # `x` is a fresh tensor from the gather above, so writing into it
            # cannot touch the embedding table.
            x[embed_rows] = embed_values.to(dtype=x.dtype)

        for i in range(self.n_layers):
            p = f"model.layers.{i}"
            h = rms_norm_gpu(x, w[f"{p}.input_layernorm.weight"], self.eps)
            h = gqa_attention_gpu(
                h,
                w[f"{p}.self_attn.q_proj.weight"],
                w[f"{p}.self_attn.k_proj.weight"],
                w[f"{p}.self_attn.v_proj.weight"],
                w[f"{p}.self_attn.o_proj.weight"],
                self.cos, self.sin, meta.positions,
                self.n_heads, self.n_kv, self.head_dim,
                backend=backend, layer_idx=i, meta=meta,
            )
            h = pc.all_reduce(h)                               # row-parallel o_proj
            x = x + h
            h = rms_norm_gpu(x, w[f"{p}.post_attention_layernorm.weight"], self.eps)
            h = swiglu_ffn_gpu(h, w[f"{p}.mlp.gate_proj.weight"],
                               w[f"{p}.mlp.up_proj.weight"], w[f"{p}.mlp.down_proj.weight"])
            h = pc.all_reduce(h)                               # row-parallel down_proj
            x = x + h

        last = x[meta.last_token_ix.long()]                   # (n_seqs, hidden)
        last = rms_norm_gpu(last, w["model.norm.weight"], self.eps)
        logits = last @ w["lm_head.weight"].T                 # (n_seqs, vocab/tp)
        return pc.all_gather_last_dim(logits)                 # (n_seqs, vocab)
