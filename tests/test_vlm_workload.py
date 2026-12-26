"""
Image workloads for the vision experiments. PURE CPU: no GPU, no server, no
model, and no COCO pixels (the images are generated here).

WHAT IS PROTECTED
-----------------
  1. **The seed decides everything.** Same seed, same requests; a different
     seed, different requests. A generator that ignored its seed would turn
     "three repetitions" into one repetition reported three times.
  2. **The requested mix is the realized mix.** A 75% repeat rate must come out
     as 75% of image slots reusing an earlier image, and "no repeats" must never
     wrap around the image list and silently measure a warm cache.
  3. **The wire shape.** Image requests are OpenAI chat `image_url` parts with
     base64 data URLs of the unmodified file bytes, the same for every engine.
  4. **Text-only requests are untouched.** The body a text-only driver sends is
     byte-for-byte what it was before image support existed.

    python3 -m pytest tests/test_vlm_workload.py -q
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path

import httpx
import pytest

from bench import run_vlm
from bench.loadgen import (
    LoadGenConfig,
    Outcome,
    RequestSpec,
    build_image_messages,
    build_request_body,
    image_data_url,
    mm_request_extras,
    sniff_image_mime,
    stream_one,
    usage_counts,
)
from bench.workloads.generator import (
    ImageWorkloadConfig,
    generate_image_workload,
    image_cost,
)
from bench.xengine import engines as xe

REPO = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((REPO / "bench" / "vlm" / "manifest_coco.json").read_text())


def tiny_manifest(n: int = 40) -> dict:
    """A manifest in the committed format, with made-up entries."""
    shapes = [(640, 480), (480, 640), (640, 640), (640, 320)]
    return {"seed": 1, "images": [
        {"file_name": f"img_{i:04d}.png", "width": shapes[i % 4][0],
         "height": shapes[i % 4][1], "bytes": 0, "sha256": f"{i:064x}"}
        for i in range(n)
    ]}


def tiny_image(width: int = 32, height: int = 24, seed: int = 0) -> bytes:
    """A small PNG: through Pillow when it is installed, else by hand."""
    try:
        from PIL import Image
    except ImportError:
        return run_vlm.synthetic_png(width, height, seed)
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (seed % 256, 10, 200)).save(buf, format="PNG")
    return buf.getvalue()


def gen(**kw) -> object:
    return generate_image_workload(ImageWorkloadConfig(**kw), MANIFEST)


# -- determinism -------------------------------------------------------------


def test_same_seed_gives_identical_requests():
    kw = dict(n_requests=120, seed=11, image_fraction=0.5, repeat_mode="fixed", repeat_rate=0.4)
    a, b = gen(**kw), gen(**kw)
    assert a.fingerprint() == b.fingerprint()
    assert [r.as_dict() for r in a.requests] == [r.as_dict() for r in b.requests]
    assert a.realized == b.realized


def test_different_seed_gives_a_different_workload():
    kw = dict(n_requests=120, image_fraction=0.5, repeat_mode="fixed", repeat_rate=0.4)
    a, b = gen(seed=1, **kw), gen(seed=2, **kw)
    assert a.fingerprint() != b.fingerprint()
    assert [r.question for r in a.requests] != [r.question for r in b.requests]


def test_changing_the_repeat_rate_does_not_change_the_image_order_or_questions():
    """Separate random streams: a repeat-rate sweep must not also be a question sweep."""
    a = gen(n_requests=60, seed=5, repeat_mode="fixed", repeat_rate=0.0)
    b = gen(n_requests=60, seed=5, repeat_mode="fixed", repeat_rate=0.5)
    assert [r.question for r in a.requests] == [r.question for r in b.requests]
    assert a.requests[0].images[0].file_name == b.requests[0].images[0].file_name


# -- the mix is honoured -----------------------------------------------------


@pytest.mark.parametrize("rate", [0.0, 0.25, 0.5, 0.75, 0.95])
def test_fixed_repeat_rate_is_honoured_exactly(rate):
    wl = gen(n_requests=200, seed=3, repeat_mode="fixed", repeat_rate=rate)
    slots = [im for r in wl.requests for im in r.images]
    repeats = sum(im.is_repeat for im in slots)
    assert repeats == round(rate * len(slots))
    assert wl.realized["repeat_rate"] == pytest.approx(rate, abs=0.5 / len(slots))
    assert wl.realized["distinct_images"] == len(slots) - repeats
    assert wl.degeneracy_warnings == []


def test_is_repeat_means_an_earlier_request_carried_the_same_image():
    wl = gen(n_requests=150, seed=9, repeat_mode="fixed", repeat_rate=0.6)
    seen: set[str] = set()
    for r in wl.requests:
        for im in r.images:
            assert im.is_repeat == (im.sha256 in seen)
            seen.add(im.sha256)


def test_no_repeat_mode_never_reuses_an_image():
    wl = gen(n_requests=300, seed=4)
    files = [im.file_name for r in wl.requests for im in r.images]
    assert len(files) == 300 == len(set(files))
    assert wl.realized["repeat_rate"] == 0.0


def test_running_out_of_fresh_images_is_an_error_not_a_silent_repeat():
    with pytest.raises(ValueError, match="more than the 40 images"):
        generate_image_workload(ImageWorkloadConfig(n_requests=41), tiny_manifest(40))


def test_repeat_pool_limits_repeats_to_the_first_images_sent():
    wl = gen(n_requests=200, seed=6, repeat_mode="fixed", repeat_rate=0.9, repeat_pool=5)
    first_sent: list[str] = []
    for r in wl.requests:
        for im in r.images:
            if im.is_repeat:
                assert im.file_name in first_sent[:5]
            elif im.file_name not in first_sent:
                first_sent.append(im.file_name)


def test_zipf_draws_only_from_the_popular_set_and_is_skewed():
    wl = gen(n_requests=400, seed=8, repeat_mode="zipf", popular_set=10, zipf_s=1.1)
    files = [im.file_name for r in wl.requests for im in r.images]
    assert len(set(files)) <= 10
    assert wl.realized["top_image_share"] > 0.2          # uniform would be 0.1
    assert wl.realized["repeat_rate"] > 0.9


@pytest.mark.parametrize("fraction", [0.0, 0.1, 0.25, 0.5, 1.0])
def test_image_fraction_is_exact(fraction):
    wl = gen(n_requests=200, seed=2, image_fraction=fraction)
    n_image = sum(1 for r in wl.requests if r.images)
    assert n_image == round(fraction * 200)
    assert all((r.kind == "image") == bool(r.images) for r in wl.requests)
    assert all(r.longest_edge is None for r in wl.requests if r.kind == "text")


def test_image_offset_gives_disjoint_images():
    a = gen(n_requests=50, seed=1, image_offset=0)
    b = gen(n_requests=50, seed=1, image_offset=50)
    fa = {im.file_name for r in a.requests for im in r.images}
    fb = {im.file_name for r in b.requests for im in r.images}
    assert len(fa) == len(fb) == 50 and not fa & fb


def test_multi_turn_chats_carry_the_image_only_on_the_first_turn():
    wl = gen(n_requests=12, seed=1, turns=4)
    for r in wl.requests:
        assert r.conversation_id == r.index // 4 and r.turn_index == r.index % 4
        assert bool(r.images) == (r.turn_index == 0)
        assert len(r.prior_questions) == r.turn_index
    assert wl.requests[3].prior_questions == tuple(q.question for q in wl.requests[:3])


def test_unique_questions_differ_from_their_first_word():
    wl = gen(n_requests=100, seed=1)
    firsts = [r.question.split()[0] for r in wl.requests]
    assert len(set(firsts)) == 100


def test_expected_image_cost_matches_the_manifest_and_longest_edge():
    for entry in MANIFEST["images"][:200]:
        tiles, tokens, expansion = image_cost(entry["width"], entry["height"], None)
        assert tokens == entry["image_tokens"]
        assert tiles == entry["grid"][0] * entry["grid"][1] + 1
        assert expansion > tokens
    # 4:3 photo: 81 tokens at 384, 405 at 768, 810 at 1152, 1,053 at 1536.
    assert [image_cost(640, 480, e)[1] for e in (384, 768, 1152, 1536)] == [81, 405, 810, 1053]
    wl = gen(n_requests=10, seed=1, longest_edge=384)
    assert {im.image_tokens for r in wl.requests for im in r.images} == {81}


def test_invalid_configs_are_rejected():
    for bad in (dict(image_fraction=1.5), dict(repeat_mode="often"),
                dict(repeat_mode="none", repeat_rate=0.5), dict(image_position="middle"),
                dict(longest_edge=0), dict(turns=0)):
        with pytest.raises(ValueError):
            gen(n_requests=4, **bad)


# -- request JSON shape ------------------------------------------------------


def test_image_data_url_carries_the_file_bytes_unchanged():
    raw = tiny_image()
    url = image_data_url(raw)
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == raw
    assert sniff_image_mime(b"\xff\xd8\xff\xe0rest") == "image/jpeg"
    with pytest.raises(ValueError):
        sniff_image_mime(b"not an image")


def test_image_first_and_text_first_order_the_content_parts():
    url = image_data_url(tiny_image())
    first = build_image_messages("What is this?", [url], position="image_first")
    assert first == [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "What is this?"},
    ]}]
    last = build_image_messages("What is this?", [url], position="text_first")
    assert [p["type"] for p in last[0]["content"]] == ["text", "image_url"]
    with pytest.raises(ValueError):
        build_image_messages("q", [url], position="middle")


def test_system_prompt_and_history_come_before_the_user_turn():
    url = image_data_url(tiny_image())
    hist = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "reply"}]
    msgs = build_image_messages("next?", [], system="Be brief.", history=hist)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[-1]["content"] == "next?"            # no image: a plain string
    assert build_image_messages("q", [url, url])[0]["content"][1]["type"] == "image_url"


def test_longest_edge_is_sent_only_when_set():
    assert mm_request_extras(None) == {}
    assert mm_request_extras(768) == {"mm_processor_kwargs": {"size": {"longest_edge": 768}}}


def test_full_request_body_for_an_image_request():
    wl = generate_image_workload(
        ImageWorkloadConfig(n_requests=3, seed=1, longest_edge=768), tiny_manifest())
    source = run_vlm.ImageSource(None, synthetic=True)
    spec = run_vlm.spec_for_request(wl.requests[0], source)
    cfg = LoadGenConfig(model="smolvlm2", extra_body={"stream_options": {"include_usage": True}})
    body = build_request_body(cfg, spec)
    assert set(body) == {"model", "messages", "max_tokens", "stream", "temperature",
                         "ignore_eos", "stream_options", "mm_processor_kwargs"}
    assert body["model"] == "smolvlm2" and body["stream"] is True and body["temperature"] == 0.0
    assert body["max_tokens"] == 64
    assert body["mm_processor_kwargs"] == {"size": {"longest_edge": 768}}
    parts = body["messages"][0]["content"]
    assert [p["type"] for p in parts] == ["image_url", "text"]
    assert parts[1]["text"] == wl.requests[0].question
    raw = base64.b64decode(parts[0]["image_url"]["url"].split(",", 1)[1])
    ref = wl.requests[0].images[0]
    assert run_vlm.image_size(raw) == (ref.width, ref.height)
    json.dumps(body)                                  # serializable as is
    assert spec.tags["images"][0]["image_tokens"] == ref.image_tokens


def test_synthetic_images_are_valid_distinct_and_reproducible():
    a, b = run_vlm.synthetic_png(64, 48, 1), run_vlm.synthetic_png(64, 48, 2)
    assert a != b and a == run_vlm.synthetic_png(64, 48, 1)
    assert run_vlm.image_size(a) == (64, 48)
    try:
        from PIL import Image
    except ImportError:
        return
    img = Image.open(io.BytesIO(a))
    img.load()
    assert img.size == (64, 48) and img.mode == "RGB"


def test_real_image_source_rejects_a_file_that_is_not_the_manifest_file(tmp_path):
    wl = generate_image_workload(ImageWorkloadConfig(n_requests=1, seed=1), tiny_manifest())
    ref = wl.requests[0].images[0]
    (tmp_path / ref.file_name).write_bytes(tiny_image())
    with pytest.raises(ValueError, match="does not match the manifest"):
        run_vlm.ImageSource(tmp_path).data_url(ref)


# -- text-only behaviour is unchanged ----------------------------------------


def test_text_only_body_and_records_are_what_they_were():
    spec = RequestSpec(request_id=3, intended_send_time=0.5, prompt="hello", max_tokens=8)
    cfg = LoadGenConfig(model="m")
    assert build_request_body(cfg, spec) == {
        "model": "m",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 8,
        "stream": True,
        "temperature": 0.0,
        "ignore_eos": True,
    }
    assert list(build_request_body(cfg, spec)) == [
        "model", "messages", "max_tokens", "stream", "temperature", "ignore_eos"]
    assert set(spec.as_dict()) == {"request_id", "intended_send_time", "prompt_chars",
                                   "max_tokens", "phase"}
    assert "capture_text" not in cfg.as_dict() and "extra_body" not in cfg.as_dict()


class _OneReply(httpx.AsyncBaseTransport):
    def __init__(self, events: list[dict]) -> None:
        self.events = events
        self.bodies: list[dict] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await request.aread()
        self.bodies.append(json.loads(request.content))
        payload = b"".join(f"data: {json.dumps(e)}\n\n".encode() for e in self.events)
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=payload + b"data: [DONE]\n\n")


def _stream(spec: RequestSpec, events: list[dict], **cfg_kw):
    transport = _OneReply(events)

    async def go():
        async with httpx.AsyncClient(transport=transport) as client:
            import time

            cfg = LoadGenConfig(url="http://fake/v1/chat/completions", **cfg_kw)
            return await stream_one(client, spec, cfg, time.perf_counter())

    return asyncio.run(go()), transport


def test_stream_one_records_usage_and_image_statistics_from_the_server():
    events = [
        {"choices": [{"delta": {"content": "a "}}]},
        {"choices": [{"delta": {"content": "cat"}, "finish_reason": "stop"}]},
        {"choices": [],
         "usage": {"prompt_tokens": 1097, "completion_tokens": 2,
                   "prompt_tokens_details": {"cached_tokens": 1072}},
         "mm": {"tiles": 13, "encode_ms": 41.5, "image_cache_hits": 1}},
    ]
    spec = RequestSpec(0, 0.0, "q", 8, messages=build_image_messages("q", []),
                       tags={"kind": "image"})
    res, transport = _stream(spec, events, capture_text=True)
    assert res.outcome == Outcome.COMPLETED and res.text == "a cat"
    assert usage_counts(res.usage) == {"prompt_tokens": 1097, "completion_tokens": 2,
                                       "cached_tokens": 1072}
    assert res.server_mm == {"tiles": 13, "encode_ms": 41.5, "image_cache_hits": 1}
    rec = res.as_dict()
    assert rec["prompt_tokens"] == 1097 and rec["cached_tokens"] == 1072
    assert rec["server_mm"]["encode_ms"] == 41.5 and rec["ttft_ms"] is not None
    assert transport.bodies[0]["messages"] == spec.messages


def test_missing_server_fields_are_none_not_zero():
    spec = RequestSpec(0, 0.0, "q", 8, tags={"kind": "text"})
    res, _ = _stream(spec, [{"choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}]}])
    rec = res.as_dict()
    assert rec["usage"] is None and rec["server_mm"] is None
    assert rec["prompt_tokens"] is None and rec["cached_tokens"] is None
    assert res.text is None                           # not captured unless asked


def test_a_text_only_result_record_has_no_image_keys():
    spec = RequestSpec(0, 0.0, "q", 8)
    res, transport = _stream(
        spec, [{"choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}]}])
    assert "server_mm" not in res.as_dict() and "tags" not in res.as_dict()
    assert transport.bodies[0]["messages"] == [{"role": "user", "content": "q"}]


# -- engine arms -------------------------------------------------------------


def test_vllm_image_arm_uses_the_smoke_test_flags():
    cmd = xe.VLLMAdapter(python="PY").launch_spec(xe.get_mm_arm("vllm-mm"), "/w", port=8011).cmd
    assert cmd[:4] == ["PY", "-m", "vllm.entrypoints.cli.main", "serve"]

    def value(flag: str) -> str:
        return cmd[cmd.index(flag) + 1]

    # scripts/vlm/vllm_smoke.py: --max-model-len 8192 --dtype half
    # --limit-mm-per-prompt.image 1 --gpu-memory-utilization 0.6
    assert value("--max-model-len") == "8192"
    assert value("--dtype") == "half"
    assert value("--limit-mm-per-prompt.image") == "1"
    assert value("--gpu-memory-utilization") == "0.6"
    assert value("--served-model-name") == "smolvlm2"
    assert "/w" in cmd


def test_image_arms_do_not_change_the_text_arm_table_or_commands():
    assert not set(xe.MM_ARMS) & set(xe.ARMS)
    assert not any(a.multimodal for a in xe.ARMS.values())
    cmd = xe.VLLMAdapter(python="PY").launch_spec(xe.get_arm("vllm"), "/w").cmd
    assert cmd[cmd.index("--max-model-len") + 1] == str(xe.MAX_MODEL_LEN)
    assert cmd[cmd.index("--dtype") + 1] == "float16"
    assert "--limit-mm-per-prompt.image" not in cmd
    ours = xe.OursAdapter(python="PY", probe_backend=False).launch_spec(
        xe.get_mm_arm("ours-mm"), "/w")
    assert ours.env["SERVING_MODEL_ID"] == "smolvlm2"
    with pytest.raises(KeyError):
        xe.get_mm_arm("vllm")


def test_ours_metrics_parser_keeps_image_sections_only_when_present():
    a = xe.OursAdapter(python="PY", probe_backend=False)
    assert set(a.parse_metrics(json.dumps({"server": {}, "scheduler": {}, "notes": 1}))) == {
        "server", "scheduler"}
    assert "multimodal" in a.parse_metrics(json.dumps({"scheduler": {}, "multimodal": {"x": 1}}))
