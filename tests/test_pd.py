"""
Phase 1B on CPU: disaggregated prefill/decode through two real schedulers.

The claim: a request prefilled on server A, its KV pulled into server B, and
decoded on B produces EXACTLY the tokens one server produces alone — over both
transports — and A's blocks come back to its pool on release or lease expiry.

    python3 -m pytest tests/test_pd.py -q
"""

from __future__ import annotations

import pytest
import torch

from serving.backends.paged_torch import PagedTorchBackend
from serving.memory.allocator import BlockAllocator
from serving.model.llama import LlamaServing
from serving.model.loader import load_config, load_llama_weights
from serving.pd.connector import (
    HostKV,
    IpcKV,
    check_compatible,
    gather_to_host,
    layout_of,
    pack_host_kv,
    unpack_host_kv,
)
from serving.scheduler.scheduler import Request, RequestState, Scheduler, SchedulerConfig
from tests.test_llama_serving import ckpt  # noqa: F401  (fixture)

BLOCK = 4
PROMPTS = {
    "a": [5, 17, 42, 9, 100, 3, 77, 11, 12],
    "b": [250, 1, 2, 3],                       # exactly one full block
    "c": [9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 99],
}
MAX_TOKENS = 10


@pytest.fixture(scope="module")
def model(ckpt):  # noqa: F811
    root, _ = ckpt
    cfg = load_config(root)
    return LlamaServing(load_llama_weights(root, cfg, device="cpu"), cfg, device="cpu"), cfg


def _stack(model, num_blocks=64):
    m, cfg = model
    alloc = BlockAllocator(num_blocks=num_blocks, block_size=BLOCK)
    be = PagedTorchBackend(num_layers=cfg["num_hidden_layers"], num_blocks=num_blocks,
                           block_size=BLOCK, n_kv_heads=cfg["num_key_value_heads"],
                           n_heads=cfg["num_attention_heads"], head_dim=cfg["head_dim"],
                           device="cpu", dtype=torch.float16)
    return alloc, be, Scheduler(m, be, alloc, SchedulerConfig(max_batch_size=8))


def _reference(model):
    _, _, s = _stack(model)
    for rid, ids in PROMPTS.items():
        s.add_request(Request(request_id=rid, prompt_ids=list(ids), max_tokens=MAX_TOKENS,
                              ignore_eos=True))
    s.run_until_idle()
    return {r.request_id: list(r.output_ids) for r in s.finished}


def _prefill(model):
    alloc, be, s = _stack(model)
    for rid, ids in PROMPTS.items():
        s.add_request(Request(request_id=rid, prompt_ids=list(ids), max_tokens=1,
                              ignore_eos=True, export_kv_s=30.0))
    s.run_until_idle()
    done = {r.request_id: r for r in s.finished}
    return alloc, be, s, done


@pytest.mark.parametrize("transport", ["ipc", "host"])
def test_pd_output_identical_to_single_server(model, transport):
    ref = _reference(model)
    p_alloc, p_be, p_sched, done = _prefill(model)
    assert len(p_sched.leases) == len(PROMPTS)
    held = sum(len(lz.blocks.block_ids) for lz in p_sched.leases.values())
    assert p_alloc.num_used == held

    d_alloc, d_be, d_sched = _stack(model)
    d_sched.executor.kv_connector = None
    from serving.pd.connector import KVConnector

    conn = KVConnector()
    conn.map_local("prefill-0", p_be)
    d_sched.executor.kv_connector = conn

    for rid, req in done.items():
        lease = p_sched.leases[req.lease_id]
        check_compatible(layout_of(p_be, BLOCK).as_dict(), layout_of(d_be, BLOCK),
                         lease.num_tokens, len(lease.blocks.block_ids))
        if transport == "ipc":
            src = IpcKV("prefill-0", list(lease.blocks.block_ids))
        else:
            src = unpack_host_kv(pack_host_kv(gather_to_host(p_be, lease.blocks.block_ids)))
            assert isinstance(src, HostKV)
        dreq = Request(request_id=rid, prompt_ids=list(PROMPTS[rid]),
                       max_tokens=MAX_TOKENS, ignore_eos=True, kv_source=src)
        assert d_sched.add_prefilled(dreq, req.output_ids[0])

    d_sched.step()            # injection happens in this step's ops
    for req in d_sched.injected_this_step:
        p_sched.release_lease(f"lease-{req.request_id}")
    d_sched.run_until_idle()

    got = {r.request_id: list(r.output_ids) for r in d_sched.finished}
    assert got == ref
    assert not p_sched.leases and p_alloc.num_used == 0, "prefill blocks not returned"
    assert conn.stats["pulls"] == len(PROMPTS)
    p_alloc.check_invariants()
    d_alloc.check_invariants()


def test_lease_expires_without_release(model):
    p_alloc, _, p_sched, _ = _prefill(model)
    now = [0.0]
    p_sched.clock = lambda: now[0]
    for lz in p_sched.leases.values():
        lz.expires_at = 5.0
    p_sched.step()
    assert p_sched.leases, "expired early"
    now[0] = 6.0
    p_sched.step()
    assert not p_sched.leases and p_alloc.num_used == 0
    assert p_sched.lease_stats["expired"] == len(PROMPTS)


def test_release_is_idempotent(model):
    _, _, p_sched, done = _prefill(model)
    lid = done["a"].lease_id
    assert p_sched.release_lease(lid) is True
    assert p_sched.release_lease(lid) is False


def test_layout_mismatch_is_refused(model):
    _, be, _ = _stack(model)
    lay = layout_of(be, BLOCK)
    bad = {**lay.as_dict(), "block_size": 16}
    with pytest.raises(ValueError, match="layout mismatch"):
        check_compatible(bad, lay, 8, 2)
    with pytest.raises(ValueError, match="need"):
        check_compatible(lay.as_dict(), lay, 9, 2)


def test_cancelled_injection_is_retired(model):
    _, _, d_sched = _stack(model)
    r = Request(request_id="x", prompt_ids=[1, 2, 3], max_tokens=4, ignore_eos=True,
                kv_source=HostKV(torch.zeros(1), torch.zeros(1)))
    d_sched.add_prefilled(r, 7)
    assert d_sched.cancel("x")
    d_sched.step()
    assert r.state == RequestState.CANCELLED and not d_sched.injecting


def test_injection_reclaims_idle_cached_blocks(model):
    """Job 17129719: the decode replica's pool filled with cached blocks of
    finished requests and no transfer was admitted again. Admission of a
    prefilled request must evict idle cache the way local admission does."""
    from serving.cache.radix import RadixCache

    m, cfg = model
    nb = 8
    alloc = BlockAllocator(num_blocks=nb, block_size=BLOCK)
    be = PagedTorchBackend(num_layers=cfg["num_hidden_layers"], num_blocks=nb,
                           block_size=BLOCK, n_kv_heads=cfg["num_key_value_heads"],
                           n_heads=cfg["num_attention_heads"], head_dim=cfg["head_dim"],
                           device="cpu", dtype=torch.float16)
    rc = RadixCache(alloc, block_copy=be.copy_block)
    s = Scheduler(m, be, alloc, SchedulerConfig(max_batch_size=8), prefix_cache=rc)
    # Fill the cache with a finished local request: 6 full blocks stay cached.
    s.add_request(Request(request_id="warm", prompt_ids=list(range(1, 22)),
                          max_tokens=4, ignore_eos=True))
    s.run_until_idle()
    assert alloc.num_free < 4, "setup: the cache should be holding the pool"

    src = HostKV(torch.zeros(1), torch.zeros(1))
    r = Request(request_id="x", prompt_ids=list(range(100, 111)), max_tokens=2,
                ignore_eos=True, kv_source=src)
    assert s.add_prefilled(r, 7)
    s._pending_ops = []
    s._admit_prefilled()
    assert r in s.running, "a transfer must evict idle cache, not wait forever"
    assert s.preemption.cache_blocks_reclaimed > 0


def test_host_payload_queue_is_bounded_in_bytes(model):
    _, _, s = _stack(model)
    s.config.max_injecting_host_bytes = 3000
    big = lambda: HostKV(torch.zeros(500), torch.zeros(500))   # noqa: E731  4000 B
    small = lambda: HostKV(torch.zeros(250), torch.zeros(250))  # noqa: E731  2000 B
    assert not s.add_prefilled(Request(request_id="a", prompt_ids=[1], max_tokens=1,
                                       kv_source=big()), 7)
    assert s.add_prefilled(Request(request_id="b", prompt_ids=[1], max_tokens=1,
                                   kv_source=small()), 7)
    assert not s.add_prefilled(Request(request_id="c", prompt_ids=[1], max_tokens=1,
                                       kv_source=small()), 7)
    assert s.add_prefilled(Request(request_id="d", prompt_ids=[1], max_tokens=1,
                                   kv_source=IpcKV("p", [0])), 7), "device pulls are not host bytes"


def test_pd_decode_sheds_host_payload_before_downloading():
    """Job 17138567: payloads were downloaded before the byte budget was
    checked, so the decode server was OOM-killed. The budget must be checked on
    the descriptor, with no fetch at all."""
    import asyncio

    import httpx

    from serving.scheduler.scheduler import SchedulerConfig
    from serving.server.app import ServerConfig, create_app

    class Stub:
        has_work = False
        config = SchedulerConfig(max_injecting_host_bytes=1000)
        injecting_host_bytes = 0

        def step(self):
            pass

        def snapshot(self):
            return {"step": 0, "running": 0, "waiting": 0, "blocks_free": 1,
                    "blocks_used": 0, "block_utilization": 0.0}

    class Tok:
        def encode_chat(self, msgs):
            return [1]

        def decode(self, ids):
            return ""

    fetched = []

    class NoFetch:
        async def get(self, url):
            fetched.append(url)
            raise AssertionError("downloaded before the budget check")

        async def post(self, url):
            return None

        async def aclose(self):
            pass

    app = create_app(Stub(), Tok(), config=ServerConfig())
    app.state.pd_client_factory = NoFetch
    desc = {"lease_id": "l", "block_ids": list(range(4)), "num_tokens": 16,
            "layout": {"block_size": 4, "num_layers": 2, "n_kv_heads": 2, "head_dim": 8,
                       "dtype": "float16"},
            "transport": "host", "endpoint": "http://p"}

    async def go():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            return await c.post("/v1/pd/decode", json={"prompt_ids": [1, 2], "first_token": 3,
                                                       "kv": desc})

    r = asyncio.run(go())
    assert r.status_code == 429 and "host budget" in r.text
    assert fetched == []
