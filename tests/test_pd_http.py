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


@pytest.mark.parametrize("stream", [False, True])
def test_proxy_output_matches_single_replica(ckpt, stream):  # noqa: F811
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
        for a in (single, pre_app, dec_app):
            await shutdown(a)
        return outs, h

    outs, health = run(go())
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
