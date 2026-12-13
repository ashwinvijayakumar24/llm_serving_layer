"""
Phase 0.3 / 1A on CPU: sharded loading, TP=1 bit-identity with the engine, and
real 2-process tensor parallelism over gloo.

A tiny random Llama (64 hidden, 4 heads, 2 KV heads, 2 layers) is written as a
TWO-FILE sharded checkpoint with an index, the format Llama 3.1 8B ships in.

    python3 -m pytest tests/test_llama_serving.py -q
"""

from __future__ import annotations

import json
import os
import socket

import pytest
import torch
import torch.multiprocessing as mp

from serving.backends.paged_torch import PagedTorchBackend
from serving.engine_iface.batch import ScheduledSeq, build_batch_meta, build_token_tensor
from serving.memory.allocator import BlockAllocator
from serving.memory.block_table import SequenceBlocks
from serving.model.llama import LlamaServing
from serving.model.loader import load_config, load_llama_weights, split_rule
from serving.parallel.context import ParallelContext

CFG = {
    "hidden_size": 64,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "num_hidden_layers": 2,
    "intermediate_size": 128,
    "vocab_size": 256,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "max_position_embeddings": 256,
    "tie_word_embeddings": False,
}
BLOCK = 4


def _full_tensors(seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    H, NH, NKV, HD, FF, V = (CFG["hidden_size"], CFG["num_attention_heads"],
                             CFG["num_key_value_heads"], CFG["head_dim"],
                             CFG["intermediate_size"], CFG["vocab_size"])

    def r(*shape, scale=0.08):
        return (torch.randn(*shape, generator=g) * scale).to(torch.float16)

    t = {"model.embed_tokens.weight": r(V, H, scale=0.5),
         "model.norm.weight": (1 + r(H, scale=0.05)),
         "lm_head.weight": r(V, H)}
    for i in range(CFG["num_hidden_layers"]):
        p = f"model.layers.{i}"
        t[f"{p}.self_attn.q_proj.weight"] = r(NH * HD, H)
        t[f"{p}.self_attn.k_proj.weight"] = r(NKV * HD, H)
        t[f"{p}.self_attn.v_proj.weight"] = r(NKV * HD, H)
        t[f"{p}.self_attn.o_proj.weight"] = r(H, NH * HD)
        t[f"{p}.mlp.gate_proj.weight"] = r(FF, H)
        t[f"{p}.mlp.up_proj.weight"] = r(FF, H)
        t[f"{p}.mlp.down_proj.weight"] = r(H, FF)
        t[f"{p}.input_layernorm.weight"] = 1 + r(H, scale=0.05)
        t[f"{p}.post_attention_layernorm.weight"] = 1 + r(H, scale=0.05)
    return t


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    """Two shard files + index, like a real multi-file HF checkpoint."""
    from safetensors.torch import save_file

    root = tmp_path_factory.mktemp("tiny_llama")
    full = _full_tensors()
    names = sorted(full)
    half = len(names) // 2
    shards = {"model-00001-of-00002.safetensors": names[:half],
              "model-00002-of-00002.safetensors": names[half:]}
    wmap = {}
    for fname, ns in shards.items():
        save_file({n: full[n].contiguous() for n in ns}, str(root / fname))
        wmap.update({n: fname for n in ns})
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}))
    (root / "config.json").write_text(json.dumps(CFG))
    return root, full


# ---------------------------------------------------------------------------
# loader
# ---------------------------------------------------------------------------


def test_loads_a_sharded_checkpoint_whole_at_tp1(ckpt):
    root, full = ckpt
    w = load_llama_weights(root, device="cpu")
    assert set(w) == set(full)
    for n, t in full.items():
        assert torch.equal(w[n], t), n


@pytest.mark.parametrize("tp", [2])
def test_tp_slices_reassemble_the_full_tensors(ckpt, tp):
    root, full = ckpt
    ranks = [
        load_llama_weights(root, device="cpu", parallel=ParallelContext(rank=r, world_size=tp))
        for r in range(tp)
    ]
    for n, t in full.items():
        dim, _ = split_rule(n)
        if dim is None:
            for w in ranks:
                assert torch.equal(w[n], t), f"replicated {n} differs on a rank"
        else:
            assert torch.equal(torch.cat([w[n] for w in ranks], dim=dim), t), n


def test_uneven_head_split_is_refused(ckpt):
    root, _ = ckpt
    with pytest.raises(ValueError, match="not divisible"):
        load_llama_weights(root, device="cpu", parallel=ParallelContext(rank=0, world_size=3))


def test_tied_embeddings_alias_at_tp1(tmp_path):
    from safetensors.torch import save_file

    full = _full_tensors()
    del full["lm_head.weight"]
    save_file(full, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({**CFG, "tie_word_embeddings": True}))
    w = load_llama_weights(tmp_path, device="cpu")
    assert w["lm_head.weight"] is w["model.embed_tokens.weight"]


# ---------------------------------------------------------------------------
# forward: a small greedy driver over the paged path
# ---------------------------------------------------------------------------

PROMPTS = [[5, 17, 42, 9, 100, 3, 77], [250, 1, 2]]
DECODE_STEPS = 6


def _greedy(
    model, n_kv_local: int, n_heads_local: int
) -> tuple[list[list[int]], list[torch.Tensor]]:
    alloc = BlockAllocator(num_blocks=64, block_size=BLOCK)
    backend = PagedTorchBackend(num_layers=CFG["num_hidden_layers"], num_blocks=64,
                                block_size=BLOCK, n_kv_heads=n_kv_local, n_heads=n_heads_local,
                                head_dim=CFG["head_dim"], device="cpu", dtype=torch.float16)
    seqs = [SequenceBlocks(alloc, seq_id=i) for i in range(len(PROMPTS))]
    outs: list[list[int]] = [[] for _ in PROMPTS]
    all_logits = []
    new = [list(p) for p in PROMPTS]
    for _ in range(DECODE_STEPS + 1):
        sched = []
        for s, ids in zip(seqs, new, strict=True):
            s.append(len(ids))
            sched.append(ScheduledSeq(blocks=s, new_token_ids=ids))
        meta = build_batch_meta(sched, device="cpu", page_size=BLOCK)
        toks = build_token_tensor(sched, device="cpu")
        logits = model.forward_varlen(toks, meta, backend)
        all_logits.append(logits.float().clone())
        nxt = torch.argmax(logits, dim=-1).tolist()
        for i, t in enumerate(nxt):
            outs[i].append(int(t))
        new = [[int(t)] for t in nxt]
    return outs, all_logits


def test_tp1_is_bit_identical_to_the_engine(ckpt):
    from engine.model_gpu import LlamaModelGPU

    root, _ = ckpt
    cfg = load_config(root)
    w = load_llama_weights(root, cfg, device="cpu")
    ours = LlamaServing(w, cfg, device="cpu")
    engine = LlamaModelGPU(w, cfg, device="cpu")
    toks_a, logits_a = _greedy(ours, CFG["num_key_value_heads"], CFG["num_attention_heads"])
    toks_b, logits_b = _greedy(engine, CFG["num_key_value_heads"], CFG["num_attention_heads"])
    assert toks_a == toks_b
    for a, b in zip(logits_a, logits_b, strict=True):
        assert torch.equal(a, b), "TP=1 path is not bit-identical to the engine"


# ---------------------------------------------------------------------------
# real TP=2 over gloo, two processes
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _tp_worker(rank: int, world: int, port: int, root: str, out_path: str) -> None:
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        pc = ParallelContext(rank=rank, world_size=world, reduce_in_fp32=True)
        cfg = load_config(root)
        w = load_llama_weights(root, cfg, device="cpu", parallel=pc)
        model = LlamaServing(w, cfg, device="cpu", parallel=pc)
        toks, logits = _greedy(model, cfg["num_key_value_heads"] // world,
                               cfg["num_attention_heads"] // world)
        if rank == 0:
            torch.save({"toks": toks, "logits": logits, "stats": pc.stats}, out_path)
    finally:
        dist.destroy_process_group()


def test_tp2_matches_tp1_over_gloo(ckpt, tmp_path):
    root, _ = ckpt
    cfg = load_config(root)
    ref = LlamaServing(load_llama_weights(root, cfg, device="cpu"), cfg, device="cpu")
    ref_toks, ref_logits = _greedy(ref, CFG["num_key_value_heads"], CFG["num_attention_heads"])

    out = tmp_path / "tp2.pt"
    mp.spawn(_tp_worker, args=(2, _free_port(), str(root), str(out)), nprocs=2, join=True)
    got = torch.load(out)
    # Two all-reduces per layer per step, one all-gather per step.
    steps = DECODE_STEPS + 1
    assert got["stats"] == {"all_reduce": 2 * CFG["num_hidden_layers"] * steps,
                            "all_gather": steps}
    # Summation order differs from TP=1, so equality is token-level plus a
    # logit tolerance near the fp16 noise floor — stated, not discovered.
    assert got["toks"] == ref_toks
    for a, b in zip(got["logits"], ref_logits, strict=True):
        assert torch.allclose(a, b, atol=2e-2, rtol=1e-2), (a - b).abs().max()
