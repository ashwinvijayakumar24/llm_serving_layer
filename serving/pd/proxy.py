"""
P/D proxy: one OpenAI-compatible endpoint in front of a prefill pool and a
decode pool (Phase 1B).

    client -> proxy -> POST prefill /v1/pd/prefill   (prompt, 1 token, KV leased)
                    -> stream the first token to the client NOW
                    -> POST decode  /v1/pd/decode    (pulls KV, keeps generating)
                    -> relay decode's tokens

TTFT is the prefill server's latency plus one hop: the first token never waits
for the KV transfer. The transfer sits between token 1 and token 2, so it shows
up in the second inter-token gap, which is why the benchmark reports that gap
on its own (`itl_first_ms`) rather than letting a mean hide it.

Routing within each pool is least-in-flight. The proxy holds no KV and no
model; it is stateless apart from in-flight counters, so it can be replicated.

    PD_PREFILL_URLS=http://h:8001 PD_DECODE_URLS=http://h:8002 \\
      uvicorn serving.pd.proxy:build_pd_proxy --factory --port 8000
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from collections.abc import AsyncGenerator, Callable

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

__all__ = ["create_pd_proxy", "build_pd_proxy"]


class _Pool:
    def __init__(self, urls: list[str]):
        if not urls:
            raise ValueError("empty pool")
        self.urls = [u.rstrip("/") for u in urls]
        self.inflight = dict.fromkeys(self.urls, 0)

    def pick(self) -> str:
        return min(self.urls, key=lambda u: self.inflight[u])


def _chunk(cid: str, created: int, model: str, delta: dict, finish: str | None) -> str:
    return "data: " + json.dumps({
        "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }) + "\n\n"


def create_pd_proxy(prefill_urls: list[str], decode_urls: list[str], *,
                    transport: str = "cuda_ipc", lease_s: float = 30.0,
                    model_id: str = "pd",
                    client_factory: Callable[[], httpx.AsyncClient] | None = None) -> FastAPI:
    app = FastAPI(title="llm serving layer — P/D proxy")
    prefill, decode = _Pool(prefill_urls), _Pool(decode_urls)
    stats = {"requests": 0, "prefill_only": 0, "errors": 0, "decode_retries": 0,
             "prefill_ms_total": 0.0, "decode_handoff_ms_total": 0.0}
    make_client = client_factory or (lambda: httpx.AsyncClient(timeout=httpx.Timeout(600.0)))

    async def _prefill(client, body: dict) -> tuple[dict | None, JSONResponse | None]:
        url = prefill.pick()
        prefill.inflight[url] += 1
        t0 = time.perf_counter()
        try:
            r = await client.post(f"{url}/v1/pd/prefill",
                                  json={**body, "stream": False, "kv_lease_s": lease_s,
                                        "kv_transport": transport})
        finally:
            prefill.inflight[url] -= 1
        stats["prefill_ms_total"] += 1e3 * (time.perf_counter() - t0)
        if r.status_code != 200:
            stats["errors"] += 1
            return None, JSONResponse(status_code=r.status_code, content=r.json())
        return r.json(), None

    async def _release_on_failure(client, pre: dict) -> None:
        """Decode failed: give the prefill replica its blocks back now, not at lease expiry."""
        kv = pre.get("kv") or {}
        if kv.get("endpoint") and kv.get("lease_id"):
            try:
                await client.post(f"{kv['endpoint']}/v1/pd/release/{kv['lease_id']}")
            except httpx.HTTPError:
                pass                     # the lease still expires on its own

    async def _open_decode(client, body: dict, pre: dict, stream: bool):
        """POST /v1/pd/decode, retrying while decode sheds with 429.

        A 429 here means the decode replica's KV intake is full, not that the
        request is bad: the prefill lease still holds the KV, so waiting and
        retrying loses nothing. Job 17144372 failed 1,034 of 1,589 pd_host
        requests because the first 429 was final. Retries stop at 80% of the
        lease so a retry never races the lease's expiry. Returns (url, response);
        the response is open (streaming) and the caller must close it.
        """
        deadline = time.monotonic() + 0.8 * lease_s
        delay = 0.05
        while True:
            url = decode.pick()
            decode.inflight[url] += 1
            try:
                req = client.build_request("POST", f"{url}/v1/pd/decode",
                                           json=_decode_body(body, pre, stream))
                r = await client.send(req, stream=True)
            finally:
                decode.inflight[url] -= 1
            if r.status_code != 429 or time.monotonic() + delay > deadline:
                return url, r
            await r.aclose()
            stats["decode_retries"] += 1
            await asyncio.sleep(delay)
            delay = min(2 * delay, 1.0)

    def _decode_body(body: dict, pre: dict, stream: bool) -> dict:
        keep = ("ignore_eos", "temperature", "top_p", "top_k", "seed")
        return {**{k: body[k] for k in keep if k in body},
                "prompt_ids": pre["prompt_ids"], "first_token": pre["first_token"],
                "kv": pre["kv"], "max_tokens": body.get("max_tokens", 128), "stream": stream}

    @app.post("/v1/chat/completions")
    async def chat(raw: Request):
        body = await raw.json()
        stats["requests"] += 1
        client = make_client()
        pre, err = await _prefill(client, body)
        if err is not None:
            await client.aclose()
            return err

        if not body.get("stream", False):
            try:
                text, reason, n_out = pre["first_text"], pre["finish_reason"], 1
                if not pre["finished"]:
                    _, r = await _open_decode(client, body, pre, False)
                    try:
                        await r.aread()
                    finally:
                        await r.aclose()
                    if r.status_code != 200:
                        stats["errors"] += 1
                        await _release_on_failure(client, pre)
                        return JSONResponse(status_code=r.status_code, content=r.json())
                    d = r.json()
                    text += d["choices"][0]["message"]["content"]
                    reason = d["choices"][0]["finish_reason"]
                    n_out += d["usage"]["completion_tokens"]
                else:
                    stats["prefill_only"] += 1
            finally:
                await client.aclose()
            return {"id": pre["id"], "object": "chat.completion", "created": int(time.time()),
                    "model": model_id,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                 "finish_reason": reason}],
                    "usage": {"prompt_tokens": len(pre["prompt_ids"]),
                              "completion_tokens": n_out,
                              "total_tokens": len(pre["prompt_ids"]) + n_out}}

        async def gen() -> AsyncGenerator[str, None]:
            cid, created = f"pd-{uuid.uuid4().hex[:12]}", int(time.time())
            try:
                yield _chunk(cid, created, model_id, {"role": "assistant"}, None)
                if pre["first_text"]:
                    yield _chunk(cid, created, model_id, {"content": pre["first_text"]}, None)
                if pre["finished"]:
                    stats["prefill_only"] += 1
                    yield _chunk(cid, created, model_id, {}, pre["finish_reason"])
                    yield "data: [DONE]\n\n"
                    return
                t0 = time.perf_counter()
                first_decode = True
                url, r = await _open_decode(client, body, pre, True)
                decode.inflight[url] += 1
                try:
                    if r.status_code != 200:
                        stats["errors"] += 1
                        await r.aclose()
                        await _release_on_failure(client, pre)
                        # A failure after tokens reached the client. Same
                        # convention as the router: an error frame and NO
                        # finish_reason or [DONE], so a client (and the
                        # benchmark) cannot mistake it for a completion.
                        yield "event: error\n"
                        yield "data: " + json.dumps({"object": "error", "error": {
                            "type": "decode_failed", "status": r.status_code}}) + "\n\n"
                        return
                    try:
                        async for line in r.aiter_lines():
                            if not line.startswith("data: "):
                                continue
                            data = line[6:]
                            if data == "[DONE]":
                                break
                            obj = json.loads(data)
                            if "error" in obj:
                                yield line + "\n\n"
                                continue
                            ch = obj["choices"][0]
                            if ch["delta"].get("role"):
                                continue
                            if first_decode and ch["delta"].get("content"):
                                stats["decode_handoff_ms_total"] += 1e3 * (time.perf_counter() - t0)
                                first_decode = False
                            yield _chunk(cid, created, model_id, ch["delta"],
                                         ch.get("finish_reason"))
                    finally:
                        await r.aclose()
                finally:
                    decode.inflight[url] -= 1
                yield "data: [DONE]\n\n"
            finally:
                await client.aclose()

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"cache-control": "no-cache", "x-accel-buffering": "no"})

    @app.get("/health")
    async def health():
        return {"status": "ok", "role": "pd-proxy", "transport": transport,
                "prefill": prefill.inflight, "decode": decode.inflight, "stats": stats,
                "capabilities": {"streaming": True, "disaggregated": True}}

    app.state.stats = stats
    return app


def build_pd_proxy() -> FastAPI:
    def urls(var: str) -> list[str]:
        return [u for u in os.environ.get(var, "").split(",") if u]

    return create_pd_proxy(urls("PD_PREFILL_URLS"), urls("PD_DECODE_URLS"),
                           transport=os.environ.get("PD_TRANSPORT", "cuda_ipc"),
                           lease_s=float(os.environ.get("PD_LEASE_S", "30")),
                           model_id=os.environ.get("SERVING_MODEL_ID", "llama-3.2-1b-instruct"))
