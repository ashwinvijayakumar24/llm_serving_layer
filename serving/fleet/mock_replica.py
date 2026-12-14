"""
A calibrated mock replica: the real replica's HTTP API, no model, no GPU.

It simulates continuous batching with a step-time model fitted from GPU
measurements, a token-capacity KV pool, and a prefix cache over chained block
hashes. Its job is to make Kubernetes behaviour (discovery, ramp-in, drain,
autoscaling) demonstrable on a laptop. It is NEVER a source of performance
numbers; docs and results must not quote latency or throughput measured on it.

Step-time model (one scheduler step):

    step_ms = base_ms + per_seq_ms * n_decoding + prefill_ms_per_token * prefill_tokens

plus a fixed `request_overhead_ms` before a request reaches the scheduler
(tokenisation, HTTP, admission on the real server).

Defaults are from Llama 3.2 1B on H200 with CUDA-graph decode
(results/p05_cuda_graph: 2.61 ms at batch 1, 4.38 ms at batch 64 -> base 2.58,
per-seq 0.028). The prefill coefficient and the per-request overhead are fitted
by scripts/fit_mock.py (job 17159263, 1B on H200 with graphs: TTFT = 20.1 ms +
0.0196 ms/token, R^2 0.989). Before the overhead term the mock's TTFT was 72%
low at 190 tokens and 6% low at 7,000; results/p2_fleet/RESULTS.md has the gap.

Text is tokenised as 4 characters per token, and a block is 16 tokens (64
characters), so the router's character-based prefix keyer and this cache agree
on block boundaries.

    python -m serving.fleet.mock_replica --port 8101
    MOCK_KV_TOKENS=65536 MOCK_PREFILL_MS_PER_TOKEN=0.02 ...
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

CHARS_PER_TOKEN = 4
BLOCK_TOKENS = 16


@dataclass(frozen=True)
class MockTiming:
    base_ms: float = 2.58
    per_seq_ms: float = 0.028
    prefill_ms_per_token: float = 0.0196
    request_overhead_ms: float = 17.5
    prefill_chunk_tokens: int = 2048
    max_batch: int = 64
    kv_tokens: int = 65_536

    @classmethod
    def from_env(cls) -> MockTiming:
        d = cls()
        g = lambda k, v: type(v)(os.environ.get(f"MOCK_{k.upper()}", v))  # noqa: E731
        return cls(**{k: g(k, getattr(d, k)) for k in d.__dataclass_fields__})


def block_hashes(text: str) -> list[str]:
    """Chained hashes of the FULL 64-char blocks: each identifies its whole prefix."""
    out, h = [], b""
    step = CHARS_PER_TOKEN * BLOCK_TOKENS
    for i in range(0, len(text) - step + 1, step):
        h = hashlib.blake2b(h + text[i:i + step].encode(), digest_size=8).digest()
        out.append(h.hex())
    return out


@dataclass
class SimRequest:
    rid: str
    prompt_tokens: int
    max_tokens: int
    hashes: list[str]
    arrived: float
    cached_tokens: int = 0
    prefilled: int = 0
    generated: int = 0
    queue: asyncio.Queue | None = None
    first_token_at: float | None = None

    @property
    def kv_tokens(self) -> int:
        return self.prompt_tokens + self.generated

    @property
    def done(self) -> bool:
        return self.generated >= self.max_tokens


@dataclass
class SimEngine:
    """Pure simulation. `step()` advances one scheduler step and returns its duration."""

    timing: MockTiming = field(default_factory=MockTiming)
    waiting: deque = field(default_factory=deque)
    running: list = field(default_factory=list)
    cache: OrderedDict = field(default_factory=OrderedDict)
    """block hash -> None, LRU order. Cached blocks not owned by a running request."""
    steps: int = 0
    hit_blocks: int = 0
    lookup_blocks: int = 0
    finished: int = 0

    def kv_in_use(self) -> int:
        return sum(r.kv_tokens for r in self.running)

    def utilization(self) -> float:
        cached = len(self.cache) * BLOCK_TOKENS
        return min(1.0, (self.kv_in_use() + cached) / self.timing.kv_tokens)

    def add(self, req: SimRequest) -> None:
        self.waiting.append(req)

    def _evict_to_fit(self, need: int) -> bool:
        free = self.timing.kv_tokens - self.kv_in_use() - len(self.cache) * BLOCK_TOKENS
        while free < need and self.cache:
            self.cache.popitem(last=False)
            free += BLOCK_TOKENS
        return free >= need

    def _admit(self) -> None:
        while self.waiting and len(self.running) < self.timing.max_batch:
            req = self.waiting[0]
            hit = 0
            for h in req.hashes:
                if h in self.cache:
                    hit += 1
                else:
                    break
            need = req.prompt_tokens + req.max_tokens - hit * BLOCK_TOKENS
            if not self._evict_to_fit(need):
                return                       # head-of-line: FCFS, like the real scheduler
            self.waiting.popleft()
            for h in req.hashes[:hit]:
                self.cache.pop(h, None)      # now owned by the running request
            self.lookup_blocks += len(req.hashes)
            self.hit_blocks += hit
            req.cached_tokens = hit * BLOCK_TOKENS
            req.prefilled = req.cached_tokens
            self.running.append(req)

    def step(self, now: float) -> tuple[float, list[tuple[SimRequest, bool]]]:
        """Returns (step seconds, [(request, finished?) for each token emitted])."""
        self._admit()
        if not self.running:
            return 0.0, []
        t = self.timing
        budget = t.prefill_chunk_tokens
        prefill_tokens = 0
        emitted: list[tuple[SimRequest, bool]] = []
        n_decode = 0
        for r in self.running:
            if r.prefilled < r.prompt_tokens:
                take = min(budget, r.prompt_tokens - r.prefilled)
                r.prefilled += take
                budget -= take
                prefill_tokens += take
                if r.prefilled < r.prompt_tokens:
                    continue
            else:
                n_decode += 1
            r.generated += 1
            emitted.append((r, r.done))
        dt = (t.base_ms + t.per_seq_ms * n_decode + t.prefill_ms_per_token * prefill_tokens) / 1e3
        still = []
        for r in self.running:
            if r.done:
                self.finished += 1
                for h in r.hashes:           # its prompt blocks become reusable cache
                    self.cache[h] = None
                    self.cache.move_to_end(h)
            else:
                still.append(r)
        self.running = still
        self.steps += 1
        return dt, emitted

    def snapshot(self) -> dict[str, Any]:
        return {
            "step": self.steps, "running": len(self.running), "waiting": len(self.waiting),
            "finished": self.finished, "block_utilization": round(self.utilization(), 4),
            "cache_cached_blocks": len(self.cache),
            "cache_block_hit_rate": (self.hit_blocks / self.lookup_blocks
                                     if self.lookup_blocks else 0.0),
        }


def create_mock_app(timing: MockTiming | None = None, replica_id: str | None = None):
    eng = SimEngine(timing or MockTiming.from_env())
    rid = replica_id or os.environ.get("FLEET_REPLICA_ID", "mock")
    state = {"draining": False, "task": None, "wake": None}

    async def loop() -> None:
        wake = state["wake"]
        while True:
            dt, emitted = eng.step(time.monotonic())
            if dt == 0.0:
                wake.clear()
                await wake.wait()
                continue
            await asyncio.sleep(dt)
            for r, fin in emitted:
                r.queue.put_nowait(fin)

    def ensure_loop() -> None:
        if state["task"] is None or state["task"].done():
            state["wake"] = asyncio.Event()
            state["task"] = asyncio.get_running_loop().create_task(loop())

    app = FastAPI(title=f"mock replica {rid}")

    @app.get("/health")
    async def health():
        ensure_loop()
        return {"status": "ok", "mock": True, "replica_id": rid,
                "draining": state["draining"], "scheduler": eng.snapshot(),
                "timing": eng.timing.__dict__}

    @app.post("/admin/drain")
    async def drain():
        state["draining"] = True
        return {"draining": True, "inflight": len(eng.running) + len(eng.waiting)}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        ensure_loop()
        body = await request.json()
        if state["draining"]:
            return JSONResponse({"error": "draining"}, status_code=503)
        text = "".join(m.get("content", "") for m in body["messages"])
        if eng.timing.request_overhead_ms > 0:
            await asyncio.sleep(eng.timing.request_overhead_ms / 1e3)
        req = SimRequest(uuid.uuid4().hex[:8], max(1, len(text) // CHARS_PER_TOKEN),
                         int(body.get("max_tokens", 128)), block_hashes(text),
                         time.monotonic(), queue=asyncio.Queue())
        eng.add(req)
        state["wake"].set()
        cid = f"chatcmpl-{req.rid}"

        def chunk(delta: dict, finish: str | None = None) -> str:
            return "data: " + json.dumps({
                "id": cid, "object": "chat.completion.chunk", "model": "mock",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}) + "\n\n"

        if not body.get("stream"):
            while not await req.queue.get():
                pass
            return {"id": cid, "object": "chat.completion", "model": "mock",
                    "choices": [{"index": 0, "finish_reason": "length",
                                 "message": {"role": "assistant",
                                             "content": "x" * req.generated}}],
                    "usage": {"prompt_tokens": req.prompt_tokens,
                              "completion_tokens": req.generated,
                              "cached_tokens": req.cached_tokens}}

        async def gen():
            yield chunk({"role": "assistant"})
            while True:
                fin = await req.queue.get()
                yield chunk({"content": "x"})
                if fin:
                    break
            yield chunk({}, "length")
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"x-accel-buffering": "no"})

    app.state.engine = eng
    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8101)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    import uvicorn

    uvicorn.run(create_mock_app(), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
