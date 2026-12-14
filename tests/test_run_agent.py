"""bench.run_agent request shape: our session hints on, other engines' off."""

from __future__ import annotations

import asyncio
import json

import httpx

from bench.run_agent import build_parser, run_turn, server_stats


def _capture():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, content=b"")          # vLLM-style: no JSON
        seen.append(json.loads(request.content))
        body = ('data: {"choices":[{"delta":{"content":"x"},"finish_reason":null}]}\n\n'
                'data: [DONE]\n\n')
        return httpx.Response(200, content=body.encode(),
                              headers={"content-type": "text/event-stream"})
    return seen, httpx.MockTransport(handler)


def _turn(**kw):
    seen, transport = _capture()

    async def go():
        async with httpx.AsyncClient(transport=transport) as c:
            return await run_turn(c, "http://s/v1/chat/completions",
                                  [{"role": "user", "content": "hi"}], "sess-1", True,
                                  "tool", 8, 5.0, **kw)
    ttft, e2e, text, ok = asyncio.run(go())
    assert ok and text == "x"
    return seen[0]


def test_session_hints_are_sent_to_our_server_by_default():
    body = _turn()
    assert body["session_id"] == "sess-1" and body["session_returns"] is True
    assert "model" not in body


def test_other_engines_get_the_same_trace_without_hints():
    body = _turn(model="llama-3.1-8b-instruct", hints=False)
    assert not {"session_id", "session_returns", "tool"} & body.keys()
    assert body["model"] == "llama-3.1-8b-instruct"
    assert body["ignore_eos"] is True and body["max_tokens"] == 8


def test_cli_flags_and_non_json_health():
    a = build_parser().parse_args(["--url", "u", "--label", "l", "--out", "o",
                                   "--model", "m", "--no-session-hints"])
    assert a.model == "m" and a.session_hints is False
    _, transport = _capture()
    orig = httpx.AsyncClient

    class C(orig):
        def __init__(self, *args, **kw):
            super().__init__(*args, transport=transport, **kw)
    httpx.AsyncClient = C
    try:
        assert asyncio.run(server_stats("http://s", [])) == {"scheduler": {}}
    finally:
        httpx.AsyncClient = orig


def _stream_turn(body: str):
    transport = httpx.MockTransport(lambda req: httpx.Response(
        200, content=body.encode(), headers={"content-type": "text/event-stream"}))

    async def go():
        async with httpx.AsyncClient(transport=transport) as c:
            return await run_turn(c, "http://s/v1/chat/completions",
                                  [{"role": "user", "content": "hi"}], "s", True, "t", 8, 5.0)
    return asyncio.run(go())


def test_a_stream_that_fails_after_tokens_is_not_an_ok_turn():
    tok = 'data: {"choices":[{"delta":{"content":"x"},"finish_reason":null}]}\n\n'
    # router/proxy convention: error frame, no finish, no [DONE]
    assert _stream_turn(tok + 'event: error\ndata: {"object":"error","error":{}}\n\n')[3] is False
    # in-band finish_reason=error
    err = 'data: {"choices":[{"delta":{},"finish_reason":"error"}]}\n\ndata: [DONE]\n\n'
    assert _stream_turn(tok + err)[3] is False
    # truncated: no finish at all
    assert _stream_turn(tok)[3] is False
    # normal, with a vLLM-style usage-only chunk at the end
    ok = ('data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n'
          'data: {"choices":[],"usage":{"completion_tokens":1}}\n\ndata: [DONE]\n\n')
    assert _stream_turn(tok + ok)[3] is True
