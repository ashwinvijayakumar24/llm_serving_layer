"""The calibrated mock replica: simulation rules and HTTP surface."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from serving.fleet.mock_replica import (
    BLOCK_TOKENS,
    MockTiming,
    SimEngine,
    SimRequest,
    block_hashes,
    create_mock_app,
)

SYS = "s" * 64 * 32          # 32 blocks of shared system prompt


def req(text, max_tokens=4, rid="a"):
    return SimRequest(rid, len(text) // 4, max_tokens, block_hashes(text), 0.0)


def run(eng, limit=10_000):
    total = 0.0
    for _ in range(limit):
        dt, _ = eng.step(0.0)
        if dt == 0.0:
            return total
        total += dt
    raise AssertionError("did not finish")


def test_block_hashes_are_chained():
    a = block_hashes("x" * 64 + "y" * 64)
    b = block_hashes("z" * 64 + "y" * 64)
    assert len(a) == 2 and a[1] != b[1]          # same block text, different prefix


def test_cache_hit_cuts_prefill_time():
    eng = SimEngine(MockTiming(prefill_ms_per_token=0.05))
    eng.add(req(SYS + "q1" * 32, rid="cold"))
    cold = run(eng)
    eng.add(req(SYS + "q2" * 32, rid="warm"))
    warm = run(eng)
    assert warm < cold * 0.5
    assert eng.hit_blocks == 32


def test_capacity_evicts_lru_cache_and_queues_fcfs():
    t = MockTiming(kv_tokens=BLOCK_TOKENS * 40, max_batch=8)
    eng = SimEngine(t)
    eng.add(req(SYS, max_tokens=4, rid="first"))          # 512 + 4 tokens: fits
    eng.add(req("b" * 64 * 30, max_tokens=4, rid="second"))  # does not fit alongside
    eng.step(0.0)
    assert [r.rid for r in eng.running] == ["first"] and len(eng.waiting) == 1
    run(eng)
    assert eng.finished == 2                               # cache evicted to admit it


def test_decode_cost_grows_with_batch():
    t = MockTiming(base_ms=2.0, per_seq_ms=0.5, prefill_ms_per_token=0.0)
    eng = SimEngine(t)
    for i in range(10):
        eng.add(req("p" * 64, max_tokens=50, rid=str(i)))
    eng.step(0.0)                                          # prefill step
    dt, emitted = eng.step(0.0)
    assert len(emitted) == 10 and abs(dt - (2.0 + 0.5 * 10) / 1e3) < 1e-9


def test_http_stream_and_health():
    app = create_mock_app(MockTiming(base_ms=0.1, per_seq_ms=0.0, prefill_ms_per_token=0.0),
                          replica_id="m0")
    with TestClient(app) as c:
        body = {"messages": [{"role": "user", "content": SYS}], "max_tokens": 5,
                "stream": True}
        with c.stream("POST", "/v1/chat/completions", json=body) as r:
            frames = [ln for ln in r.iter_lines() if ln.startswith("data:")]
        content = [json.loads(f[5:])["choices"][0]["delta"].get("content")
                   for f in frames if f != "data: [DONE]"]
        assert content.count("x") == 5 and frames[-1] == "data: [DONE]"
        h = c.get("/health").json()
        assert h["scheduler"]["finished"] == 1 and h["replica_id"] == "m0"
        nb = c.post("/v1/chat/completions", json={**body, "stream": False}).json()
        assert nb["usage"]["cached_tokens"] == 32 * BLOCK_TOKENS
        c.post("/admin/drain")
        assert c.post("/v1/chat/completions", json=body).status_code == 503
