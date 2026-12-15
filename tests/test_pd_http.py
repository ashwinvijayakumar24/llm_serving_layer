"""
Phase 1B over HTTP, on CPU: client -> P/D proxy -> prefill replica + decode
replica, versus the same request on one replica. Text must match exactly,
streaming and not, and the prefill replica must end with no leases and no
used blocks.

All three apps run in-process; an httpx transport routes by hostname, so the
decode replica's KV fetch really goes through the prefill replica's HTTP
endpoint.

    python3 -m pytest tests/test_pd_http.py -q
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
import torch

from serving.backends.paged_torch import PagedTorchBackend
from serving.memory.allocator import BlockAllocator
from serving.model.llama import LlamaServing
from serving.model.loader import load_config, load_llama_weights
from serving.pd.proxy import create_pd_proxy
from serving.scheduler.scheduler import Scheduler, SchedulerConfig
from serving.server.app import create_app
from tests.test_llama_serving import ckpt  # noqa: F401  (fixture)
from tests.test_server import run, shutdown

BLOCK = 4


class ByteTokenizer:
    def encode_chat(self, messages):
        text = " ".join(m["content"] for m in messages)
        return [3 + (b % 240) for b in text.encode()]

    def decode(self, ids):
        return "".join(f"<{int(t)}>" for t in ids)


class Router(httpx.AsyncBaseTransport):
    def __init__(self, apps: dict[str, object]):
        self.t = {h: httpx.ASGITransport(app=a) for h, a in apps.items()}

    async def handle_async_request(self, request):
        return await self.t[request.url.host].handle_async_request(request)


def _replica(root):
    cfg = load_config(root)
    model = LlamaServing(load_llama_weights(root, cfg, device="cpu"), cfg, device="cpu")
    alloc = BlockAllocator(num_blocks=128, block_size=BLOCK)
    be = PagedTorchBackend(num_layers=cfg["num_hidden_layers"], num_blocks=128, block_size=BLOCK,
                           n_kv_heads=cfg["num_key_value_heads"],
                           n_heads=cfg["num_attention_heads"], head_dim=cfg["head_dim"],
                           device="cpu", dtype=torch.float16)
    sched = Scheduler(model, be, alloc, SchedulerConfig(max_batch_size=8))
    return create_app(sched, ByteTokenizer()), sched


def _body(stream, prompt="hello paged world", n=9):
    return {"model": "x", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": n, "ignore_eos": True, "stream": stream}


def _sse_text(raw: str) -> str:
    out = []
    for line in raw.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            obj = json.loads(line[6:])
            if "choices" in obj:
                out.append(obj["choices"][0]["delta"].get("content", ""))
    return "".join(out)


@pytest.mark.parametrize("download", ["loop", "thread"])
@pytest.mark.parametrize("stream", [False, True])
def test_proxy_output_matches_single_replica(ckpt, stream, download):  # noqa: F811
    root, _ = ckpt
    single, _ = _replica(root)
    pre_app, pre_sched = _replica(root)
    dec_app, dec_sched = _replica(root)
    apps = {"single": single, "prefill": pre_app, "decode": dec_app}

    def client():
        return httpx.AsyncClient(transport=Router(apps), timeout=30.0)

    dec_app.state.pd_client_factory = client
    proxy = create_pd_proxy(["http://prefill"], ["http://decode"], transport="host",
                            client_factory=client)
    apps["proxy"] = proxy

    async def go():
        if download == "thread":
            # The decode replica downloads on a worker thread with a blocking
            # getter; here the getter hops back to this loop's in-process apps.
            main = asyncio.get_running_loop()

            def sync_get(url):
                async def fetch():
                    async with client() as c2:
                        r = await c2.get(url)
                        r.raise_for_status()
                        return r.content
                return asyncio.run_coroutine_threadsafe(fetch(), main).result(30)
            dec_app.state.pd_sync_get = sync_get
        async with client() as c:
            outs = {}
            for host in ("single", "proxy"):
                prompts = ["hello paged world", "a much longer prompt that spans blocks", "q"]
                res = []
                for p in prompts:
                    r = await c.post(f"http://{host}/v1/chat/completions", json=_body(stream, p))
                    assert r.status_code == 200, r.text
                    res.append(_sse_text(r.text) if stream
                               else r.json()["choices"][0]["message"]["content"])
                outs[host] = res
            h = (await c.get("http://proxy/health")).json()
            dh = (await c.get("http://decode/health")).json()
            ph = (await c.get("http://prefill/health")).json()
        for a in (single, pre_app, dec_app):
            await shutdown(a)
        return outs, h, dh, ph

    outs, health, dec_health, pre_health = run(go())
    # Every stage of the host handoff is timed, on the side where it happens.
    dt = dec_health["pd"]["host_timing"]
    for k in ("fetch_slot_wait", "download", "unpack", "inject_wait"):
        assert dt[f"{k}_n"] == 3 and dt[f"{k}_ms"] >= 0, k
    assert pre_health["pd"]["host_timing"]["pack_n"] == 3
    assert dt.get("threaded_n", 0) == (3 if download == "thread" else 0)
    assert outs["proxy"] == outs["single"]
    assert all(len(t) > 0 for t in outs["single"])
    assert health["stats"]["errors"] == 0
    assert not pre_sched.leases, "prefill replica still holds leases"
    assert pre_sched.allocator.num_used == 0 or pre_sched.prefix_cache is not None
    assert pre_sched.lease_stats["released"] == 3


def test_ipc_transport_refused_on_cpu_pool(ckpt):  # noqa: F811
    root, _ = ckpt
    pre_app, pre_sched = _replica(root)
    dec_app, _ = _replica(root)
    apps = {"prefill": pre_app, "decode": dec_app}

    def client():
        return httpx.AsyncClient(transport=Router(apps), timeout=30.0)

    dec_app.state.pd_client_factory = client
    proxy = create_pd_proxy(["http://prefill"], ["http://decode"], transport="cuda_ipc",
                            client_factory=client)
    apps["proxy"] = proxy

    async def go():
        async with client() as c:
            r = await c.post("http://proxy/v1/chat/completions", json=_body(False))
        for a in (pre_app, dec_app):
            await shutdown(a)
        return r

    r = run(go())
    assert r.status_code == 502
    assert r.json()["error"]["type"] == "kv_transfer_failed"
    # The proxy releases the lease on decode failure instead of waiting 30 s.
    assert not pre_sched.leases and pre_sched.lease_stats["released"] == 1


# --- proxy behaviour when decode sheds (job 17144372) -----------------------

def _stub_pd_apps(decode_429s: int):
    """Prefill/decode stubs: no model, only the wire protocol the proxy speaks."""
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse, StreamingResponse

    pre_app, dec_app = FastAPI(), FastAPI()
    state = {"decode_calls": 0, "released": 0}

    @pre_app.post("/v1/pd/prefill")
    async def prefill(body: dict):
        return {"id": "p1", "first_text": "A", "first_token": 65, "finished": False,
                "finish_reason": None, "prompt_ids": [1, 2, 3],
                "kv": {"endpoint": "http://prefill", "lease_id": "L1"}}

    @pre_app.post("/v1/pd/release/{lease_id}")
    async def release(lease_id: str):
        state["released"] += 1
        return {"released": True}

    @dec_app.post("/v1/pd/decode")
    async def decode(body: dict):
        state["decode_calls"] += 1
        if state["decode_calls"] <= decode_429s:
            return JSONResponse(status_code=429, content={"error": {"type": "queue_full"}})
        if not body.get("stream"):
            return {"choices": [{"message": {"content": "BC"}, "finish_reason": "length"}],
                    "usage": {"completion_tokens": 2}}

        async def gen():
            for t in ("B", "C"):
                yield "data: " + json.dumps({"choices": [{"delta": {"content": t},
                                                          "finish_reason": None}]}) + "\n\n"
            yield "data: " + json.dumps({"choices": [{"delta": {},
                                                      "finish_reason": "length"}]}) + "\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")

    return pre_app, dec_app, state


@pytest.mark.parametrize("stream", [False, True])
def test_proxy_retries_decode_429_instead_of_failing(stream):
    pre_app, dec_app, state = _stub_pd_apps(decode_429s=2)
    apps: dict[str, object] = {"prefill": pre_app, "decode": dec_app}
    client = lambda: httpx.AsyncClient(transport=Router(apps))  # noqa: E731
    proxy = create_pd_proxy(["http://prefill"], ["http://decode"], transport="host",
                            lease_s=30.0, client_factory=client)
    apps["proxy"] = proxy

    async def go():
        async with client() as c:
            r = await c.post("http://proxy/v1/chat/completions", json=_body(stream))
            h = (await c.get("http://proxy/health")).json()
            return r, h

    r, h = asyncio.run(go())
    assert r.status_code == 200
    text = _sse_text(r.text) if stream else r.json()["choices"][0]["message"]["content"]
    assert text == "ABC"
    assert state["decode_calls"] == 3
    assert h["stats"]["decode_retries"] == 2 and h["stats"]["errors"] == 0


def test_proxy_decode_failure_mid_stream_is_not_a_completion():
    # lease_s=0 leaves no retry budget: the first 429 is final.
    pre_app, dec_app, state = _stub_pd_apps(decode_429s=99)
    apps: dict[str, object] = {"prefill": pre_app, "decode": dec_app}
    client = lambda: httpx.AsyncClient(transport=Router(apps))  # noqa: E731
    proxy = create_pd_proxy(["http://prefill"], ["http://decode"], transport="host",
                            lease_s=0.0, client_factory=client)
    apps["proxy"] = proxy

    async def go():
        async with client() as c:
            return await c.post("http://proxy/v1/chat/completions", json=_body(True))

    r = asyncio.run(go())
    assert "decode_failed" in r.text
    assert "[DONE]" not in r.text and '"finish_reason": "error"' not in r.text
    assert state["released"] == 1            # the lease is handed back, not left to expire
