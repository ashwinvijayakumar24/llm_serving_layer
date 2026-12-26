"""
Image requests over HTTP, on CPU (milestone M4): content parts, the prompt
layout, thread-pool preprocessing, the encode stage, the tile budget, and the
response fields the benchmark client reads.

The app, the scheduler, the encode stage, the caches and batch assembly are
real. The model, the vision encoder, the image processor and the tokenizer are
the stand-ins in tests/mm_rig.py: they have the real shapes (SmolVLM2's ids,
384-pixel tiles, 81 vectors per tile) and made-up arithmetic.

Requests are built with the BENCHMARK CLIENT'S OWN builders
(`bench.loadgen.build_image_messages`, `image_data_url`, `mm_request_extras`)
and sent with its streaming client (`stream_one`), so these tests fail if the
server and the client drift apart.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import torch

from bench.loadgen import (
    LoadGenConfig,
    Outcome,
    RequestSpec,
    build_image_messages,
    image_data_url,
    mm_request_extras,
    stream_one,
    usage_counts,
)
from serving.backends.paged_torch import PagedTorchBackend
from serving.cache.radix import RadixCache
from serving.memory.allocator import BlockAllocator
from serving.metrics import prometheus as prom
from serving.model.profile import LLAMA3, SMOLVLM2
from serving.multimodal import prompt as P
from serving.multimodal.image_cache import ImageCache
from serving.multimodal.tiles import expansion_length, tile_grid
from serving.scheduler.scheduler import Scheduler, SchedulerConfig
from serving.server.app import HFChatTokenizer, ServerConfig, create_app
from serving.server.multimodal import (
    ImageRequestError,
    MultimodalConfig,
    MultimodalRuntime,
    decode_data_url,
    requested_longest_edge,
)
from tests.mm_rig import (
    SMOL_IMAGE_TOKEN,
    SMOL_STOP,
    PilImageProcessor,
    PooledVision,
    SmolLikeTokenizer,
    SmolShapedModel,
    png_bytes,
)
from tests.test_preemption import DTYPE, HEAD_DIM, N_HEADS, N_KV_HEADS, N_LAYERS

torch.set_num_threads(1)
URL = "http://replica/v1/chat/completions"
EDGE = 768          # 64 x 48 picture -> 2 x 2 tiles + global = 5 tiles, 405 image positions
GRID = tile_grid(48, 64, longest_edge=EDGE)
MODEL = SmolShapedModel()


# ---------------------------------------------------------------------------
# rig
# ---------------------------------------------------------------------------


def make_app(*, prefix_cache=True, image_cache_bytes=64 << 20, num_blocks=1024,
             multimodal=True, max_images=4, max_image_bytes=1 << 20, max_prompt_tokens=8192,
             **sched_cfg):
    alloc = BlockAllocator(num_blocks=num_blocks, block_size=16, watermark_blocks=8)
    backend = PagedTorchBackend(
        num_layers=N_LAYERS, num_blocks=num_blocks, block_size=16, n_kv_heads=N_KV_HEADS,
        n_heads=N_HEADS, head_dim=HEAD_DIM, device="cpu", dtype=DTYPE)
    cache = RadixCache(alloc, block_copy=backend.copy_block) if prefix_cache else None
    sched_cfg.setdefault("max_prefill_tokens", 512)
    sched = Scheduler(MODEL, backend, alloc,
                      SchedulerConfig(stop_ids=frozenset({SMOL_STOP}), **sched_cfg),
                      prefix_cache=cache,
                      image_cache=ImageCache(image_cache_bytes, dtype=DTYPE))
    vision, proc = PooledVision(), PilImageProcessor()
    sched.executor.vision = vision
    sched.executor.image_token_id = SMOL_IMAGE_TOKEN
    rt = MultimodalRuntime(proc, MultimodalConfig(
        model_id="fake-smolvlm2", revision="test", max_images_per_request=max_images,
        max_image_bytes=max_image_bytes)) if multimodal else None
    tok = SmolLikeTokenizer()
    app = create_app(sched, tok, multimodal=rt, config=ServerConfig(
        model_id="smolvlm2", idle_sleep_s=0.001, disconnect_poll_s=0.01,
        max_prompt_tokens=max_prompt_tokens))
    return SimpleNamespace(app=app, sched=sched, vision=vision, proc=proc, tok=tok, rt=rt,
                           alloc=alloc, prefix=cache)


def client_for(rig) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=rig.app),
                             base_url="http://replica", timeout=60.0)


def spec(i, question, images=(), *, edge=EDGE, position="image_first", system=None,
         history=(), max_tokens=4) -> RequestSpec:
    return RequestSpec(
        request_id=i, intended_send_time=0.0, prompt=question, max_tokens=max_tokens,
        messages=build_image_messages(question, [image_data_url(b) for b in images],
                                      position=position, system=system, history=history),
        extra_body=mm_request_extras(edge if images else None) or None)


CFG = LoadGenConfig(url=URL, model="smolvlm2", ignore_eos=True, capture_text=True,
                    request_timeout_s=60.0,
                    extra_body={"stream_options": {"include_usage": True}})


def drive(rig, specs, concurrent=False):
    """Send specs with the benchmark's streaming client. Returns its results."""

    async def go():
        async with client_for(rig) as c:
            if concurrent:
                out = await asyncio.gather(*(stream_one(c, s, CFG, 0.0) for s in specs))
            else:
                out = [await stream_one(c, s, CFG, 0.0) for s in specs]
            metrics = (await c.get("/metrics")).json()
            prom_text = (await c.get("/metrics/prometheus")).text
            health = (await c.get("/health")).json()
        await rig.app.state.scheduler_loop.aclose()
        return list(out), metrics, prom_text, health

    return asyncio.run(go())


def post(rig, body):
    async def go():
        async with client_for(rig) as c:
            r = await c.post("/v1/chat/completions", json=body)
        await rig.app.state.scheduler_loop.aclose()
        return r

    return asyncio.run(go())


def image_body(urls, text="what is this?", **extra):
    return {"model": "smolvlm2", "max_tokens": 3, "ignore_eos": True, "stream": False,
            "mm_processor_kwargs": {"size": {"longest_edge": EDGE}},
            "messages": build_image_messages(text, urls), **extra}


A, B = png_bytes(1), png_bytes(2)


# ---------------------------------------------------------------------------
# the prompt layout
# ---------------------------------------------------------------------------


def as_text(segments) -> str:
    return "".join(s if isinstance(s, str) else "<image>" for s in segments)


def test_chat_layout_strings():
    img = P.ImagePart
    assert as_text(P.chat_segments([("user", [img(0), "What is it?"])])) == \
        "<|im_start|>User:<image>What is it?<end_of_utterance>\nAssistant:"
    # Text first: a space follows the colon.
    assert as_text(P.chat_segments([("user", ["What is it?", img(0)])])) == \
        "<|im_start|>User: What is it?<image><end_of_utterance>\nAssistant:"
    assert as_text(P.chat_segments([("user", ["hello"])])) == \
        "<|im_start|>User: hello<end_of_utterance>\nAssistant:"
    multi = P.chat_segments([
        ("system", ["Be brief."]),
        ("user", [img(0), img(1), "Compare."]),
        ("assistant", ["Both are cats."]),
        ("user", ["And now?"]),
    ])
    assert as_text(multi) == (
        "<|im_start|>System: Be brief.<end_of_utterance>\n"
        "User:<image><image>Compare.<end_of_utterance>\n"
        "Assistant: Both are cats.<end_of_utterance>\n"
        "User: And now?<end_of_utterance>\nAssistant:")
    assert [type(s).__name__ for s in multi] == ["str", "ImagePart", "ImagePart", "str"]


def test_general_builder_equals_the_single_image_builder():
    tok = SmolLikeTokenizer()
    question = "Can you describe this image?"
    q_ids = tok.encode_text(question)
    msgs = [("user", [P.ImagePart(0), question])]
    for w, h, edge in [(640, 480, 1536), (480, 640, 1536), (384, 384, 384), (640, 480, 768)]:
        g = tile_grid(h, w, longest_edge=edge)
        got = P.build_chat_ids(msgs, [g], tok.encode_text)
        want = [*tok.encode_text("<|im_start|>User:"), *P.expand_image_ids(g), *q_ids,
                *tok.encode_text("<end_of_utterance>\nAssistant:")]
        assert got == want
        virt = P.build_chat_virtual_ids(msgs, [(g, 77)], tok.encode_text)
        assert P.real_ids(virt) == got
        assert sum(1 for t in virt if t < 0) == g.image_tokens


def test_literal_image_token_in_text_is_refused():
    tok = SmolLikeTokenizer()
    with pytest.raises(ValueError, match="image placeholder"):
        P.build_chat_ids([("user", ["look: <image>"])], (), tok.encode_text)


def test_same_image_twice_in_one_conversation_reuses_its_virtual_ids():
    tok = SmolLikeTokenizer()
    ids = P.build_chat_virtual_ids(
        [("user", [P.ImagePart(0), "a"]), ("assistant", ["b"]), ("user", [P.ImagePart(0), "c"])],
        [(GRID, 5)], tok.encode_text)
    virt = [t for t in ids if t < 0]
    assert len(virt) == 2 * GRID.image_tokens and len(set(virt)) == GRID.image_tokens


class _HFTok:
    """The two calls HFChatTokenizer makes on a Hugging Face tokenizer."""

    def __init__(self):
        self.inner = SmolLikeTokenizer()
        self.template_calls = 0

    def encode(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return self.inner.encode_text(text)

    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        self.template_calls += 1
        return [5, 6, 7]

    def decode(self, ids, skip_special_tokens=True):
        return self.inner.decode(ids)


def test_text_only_chat_on_the_smolvlm2_profile_uses_the_shared_layout():
    hf = _HFTok()
    tok = HFChatTokenizer(hf, profile=SMOLVLM2)
    ids = tok.encode_chat([{"role": "system", "content": "Be brief."},
                           {"role": "user", "content": "hi"}])
    assert hf.template_calls == 0
    assert hf.inner.texts[-1] == (
        "<|im_start|>System: Be brief.<end_of_utterance>\nUser: hi<end_of_utterance>\n"
        "Assistant:")
    assert ids[0] == 1 and ids.count(SMOL_STOP) == 2
    # A Llama profile still goes through the tokenizer's own template.
    assert HFChatTokenizer(hf, profile=LLAMA3).encode_chat([{"role": "user", "content": "x"}]) \
        == [5, 6, 7]
    assert HFChatTokenizer(hf).encode_chat([{"role": "user", "content": "x"}]) == [5, 6, 7]
    assert hf.template_calls == 2


PROC_DIR = os.environ.get("SMOLVLM_PROCESSOR_DIR")


@pytest.mark.skipif(
    not PROC_DIR or not (Path(PROC_DIR) / "tokenizer.json").exists(),
    reason="set SMOLVLM_PROCESSOR_DIR to compare the chat layout with Hugging Face")
def test_chat_layout_equals_the_hugging_face_processor():
    """Text first, several images, system and assistant turns: ids equal the
    real processor's `input_ids`."""
    pytest.importorskip("torchvision")
    transformers = pytest.importorskip("transformers")
    from PIL import Image

    proc = transformers.AutoProcessor.from_pretrained(PROC_DIR)
    tok = HFChatTokenizer(proc.tokenizer, profile=SMOLVLM2)
    sizes = [(640, 480), (480, 640), (384, 384)]
    cases = [
        [("user", [0, "What is in this picture?"])],
        [("user", ["What is in this picture?", 0])],
        [("system", ["You are a careful assistant."]), ("user", [0, "Describe it."])],
        [("user", [0, 1, "Compare the two pictures."])],
        [("user", ["First", 0, "then", 1, "and", 2])],
        [("user", [0, "What is this?"]), ("assistant", ["A cat."]), ("user", ["Colour?"])],
        [("user", ["Just text, no image."])],
    ]
    for case in cases:
        hf_msgs, ours, n = [], [], 0
        for role, parts in case:
            content, mine = [], []
            for part in parts:
                if isinstance(part, int):
                    content.append({"type": "image"})
                    mine.append(P.ImagePart(part))
                    n = max(n, part + 1)
                else:
                    content.append({"type": "text", "text": part})
                    mine.append(part)
            hf_msgs.append({"role": role, "content": content})
            ours.append((role, mine))
        text = proc.apply_chat_template(hf_msgs, add_generation_prompt=True, tokenize=False)
        assert text == as_text(P.chat_segments(ours)), case
        grids = [tile_grid(h, w) for (w, h) in sizes[:n]]
        if n:
            images = [Image.new("RGB", s, (90, 120, 60)) for s in sizes[:n]]
            want = proc(text=text, images=images, return_tensors="pt")["input_ids"][0].tolist()
        else:
            want = proc.tokenizer(text, add_special_tokens=False)["input_ids"]
        assert P.build_chat_ids(ours, grids, tok.encode_text) == want, case


# ---------------------------------------------------------------------------
# input parsing
# ---------------------------------------------------------------------------


def test_data_url_parsing():
    url = image_data_url(A)
    assert decode_data_url(url, 1 << 20) == A
    for bad in ["https://example.com/cat.png", "", "data:image/png;base64", 7,
                "data:image/png," + base64.b64encode(A).decode(),
                "data:image/png;base64,@@@not base64@@@", "data:image/png;base64,"]:
        with pytest.raises(ImageRequestError) as e:
            decode_data_url(bad, 1 << 20)
        assert e.value.status == 400
    with pytest.raises(ImageRequestError) as e:
        decode_data_url(url, len(A) - 1)
    assert e.value.status == 413


def test_longest_edge_spellings():
    assert requested_longest_edge(None, None) is None
    assert requested_longest_edge(768, None) == 768
    assert requested_longest_edge(None, {"size": {"longest_edge": 768}}) == 768
    assert requested_longest_edge(None, {"longest_edge": 384}) == 384
    assert requested_longest_edge(768, {"size": {"longest_edge": 768}}) == 768
    for edge, kw in [(768, {"size": {"longest_edge": 384}}), (None, {"do_resize": False}),
                     (None, {"size": {"height": 10}}), (None, {"size": 5}), ("big", None),
                     (True, None), (None, [1])]:
        with pytest.raises(ImageRequestError):
            requested_longest_edge(edge, kw)


def test_inspect_reads_the_header_only_and_hashes_bytes_and_settings():
    rt = MultimodalRuntime(PilImageProcessor(), MultimodalConfig(revision="r1"))
    a = rt.inspect(A, EDGE)
    assert (a.width, a.height, a.mime, a.n_tiles, a.image_tokens) == (64, 48, "image/png", 5, 405)
    assert a.expansion_len == expansion_length(GRID)
    assert rt.image_processor.calls == [], "inspect must not preprocess"
    assert rt.inspect(A, EDGE).key == a.key
    assert rt.inspect(B, EDGE).key != a.key
    assert rt.inspect(A, None).key != a.key and rt.inspect(A, None).n_tiles == 13
    other_model = MultimodalRuntime(PilImageProcessor(), MultimodalConfig(revision="r2"))
    assert other_model.inspect(A, EDGE).key != a.key
    assert rt.inspect(png_bytes(1, fmt="JPEG"), EDGE).mime == "image/jpeg"
    for data, status in [(b"not an image", 400), (png_bytes(1, fmt="GIF"), 415),
                         (png_bytes(1, fmt="BMP"), 415)]:
        with pytest.raises(ImageRequestError) as e:
            rt.inspect(data, EDGE)
        assert e.value.status == status
    for edge in (100, 5000):
        with pytest.raises(ImageRequestError, match="longest_edge must be between"):
            rt.inspect(A, edge)
    small = MultimodalRuntime(PilImageProcessor(), MultimodalConfig(max_image_pixels=1000))
    with pytest.raises(ImageRequestError) as e:
        small.inspect(A, EDGE)
    assert e.value.status == 413
    pixels, secs = rt.preprocess(A, a)
    assert tuple(pixels.shape) == (5, 3, 384, 384) and secs > 0


# ---------------------------------------------------------------------------
# the benchmark client's contract
# ---------------------------------------------------------------------------


def test_final_chunk_parses_the_way_the_benchmark_expects():
    rig = make_app()
    results, metrics, prom_text, health = drive(rig, [
        spec(0, "What is in this picture?", [A]),
        spec(1, "What is in this picture?", [A]),          # same image again: a cache hit
        spec(2, "Plain text question."),
    ])
    first, second, text = results
    assert all(r.outcome == Outcome.COMPLETED for r in results), [r.error for r in results]

    # `usage`, as bench.loadgen.usage_counts reads it
    counts = usage_counts(first.usage)
    assert counts["completion_tokens"] == 4 and counts["cached_tokens"] == 0
    assert counts["prompt_tokens"] == expansion_length(GRID) + len(
        "<|im_start|>User:What is in this picture?<end_of_utterance>\nAssistant:") - (
        len("<|im_start|>") - 1) - (len("<end_of_utterance>") - 1)
    assert first.usage["total_tokens"] == counts["prompt_tokens"] + 4

    # `mm`, as bench/run_vlm.py's StubServer defines the contract
    stub_fields = {"images", "tiles", "image_tokens", "image_cache_hits", "image_cache_misses",
                   "preprocess_ms", "encode_wait_ms", "encode_ms", "prefill_ms"}
    mm = first.server_mm
    assert stub_fields <= set(mm)
    assert (mm["images"], mm["tiles"], mm["image_tokens"]) == (1, 5, 405)
    assert (mm["image_cache_hits"], mm["image_cache_misses"]) == (0, 1)
    assert mm["preprocess_ms"] > 0 and mm["encode_ms"] > 0 and mm["prefill_ms"] > 0
    assert mm["encode_wait_ms"] >= 0 and mm["decode_ms"] is not None
    assert all(isinstance(mm[k], int | float) for k in stub_fields)

    # The repeat: no preprocessing, no encoding, and the prefix cache reused the image.
    mm2 = second.server_mm
    assert (mm2["image_cache_hits"], mm2["image_cache_misses"]) == (1, 0)
    assert mm2["preprocess_ms"] == 0 and mm2["encode_ms"] == 0 and mm2["tiles_encoded"] == 0
    assert usage_counts(second.usage)["cached_tokens"] >= 400
    assert second.text == first.text
    assert len(rig.proc.calls) == 1 and rig.vision.calls == [5]

    # A text request on the same server: usage, no `mm`.
    assert text.server_mm is None and usage_counts(text.usage)["prompt_tokens"] > 0
    assert text.text and text.text != first.text

    # /metrics `multimodal` section (StubServer.metrics names)
    sec = metrics["multimodal"]
    assert sec["image_requests_total"] == 2 and sec["tiles_encoded_total"] == 5
    assert sec["max_encode_tiles_per_step"] == 0
    cache = sec["image_cache"]
    assert {"hits_total", "misses_total", "evictions_total", "bytes_used", "bytes_budget",
            "entries"} <= set(cache)
    assert (cache["hits_total"], cache["misses_total"], cache["entries"]) == (1, 1, 1)
    assert cache["bytes_budget"] == 64 << 20 and cache["bytes_used"] == 405 * 32 * 8
    assert sec["preprocess"]["images_preprocessed_total"] == 1
    assert sec["preprocess"]["preprocess_skipped_total"] == 1

    # Prometheus: ImageCacheStats under llm_image_cache_*, and the stage timers.
    for name in ("llm_image_cache_hits_total 1", "llm_image_cache_misses_total 1",
                 "llm_image_cache_entries 1", "llm_image_cache_budget_bytes",
                 "llm_image_cache_in_flight 0", "llm_mm_tiles_encoded_total 5",
                 "llm_mm_image_requests_total 2", "llm_mm_preprocess_ms_count 2",
                 "llm_mm_encode_ms_count 2", "llm_mm_encode_wait_ms_count 2",
                 "llm_prefill_server_ms_count 3", "llm_decode_server_ms_count 3"):
        assert name in prom_text, name
    caps = health["capabilities"]["multimodal"]
    assert caps["images"] is True and caps["image_cache_bytes"] == 64 << 20
    assert rig.sched.image_cache.bytes_pinned == 0


def test_every_image_cache_stat_is_exported_with_the_image_cache_prefix():
    rig = make_app()
    drive(rig, [spec(0, "q", [A])])
    fams = {f.name for f in prom.server_families(rig.app.state.metrics, rig.sched)}
    stats = rig.sched.image_cache.stats()
    for name in stats.COUNTERS:
        assert f"llm_image_cache_{name}_total" in fams
    for name in stats.GAUGES:
        assert f"llm_image_cache_{name}" in fams


def test_text_only_server_exposition_has_no_image_families():
    rig = make_app(multimodal=False, image_cache_bytes=0)
    results, metrics, prom_text, health = drive(rig, [spec(0, "hello")])
    assert results[0].outcome == Outcome.COMPLETED
    assert "image_cache" not in prom_text and "llm_mm_" not in prom_text
    assert "multimodal" not in metrics and health["capabilities"]["multimodal"] is False
    assert not any(k.startswith(("mm_", "image_cache_")) for k in metrics["scheduler"])


def test_no_usage_chunk_unless_asked_for():
    rig = make_app()

    async def go():
        async with client_for(rig) as c:
            body = {"model": "smolvlm2", "max_tokens": 3, "stream": True, "ignore_eos": True,
                    "messages": build_image_messages("q", [image_data_url(A)]),
                    **mm_request_extras(EDGE)}
            plain = (await c.post("/v1/chat/completions", json=body)).text
            body["stream_options"] = {"include_usage": True}
            asked = (await c.post("/v1/chat/completions", json=body)).text
        await rig.app.state.scheduler_loop.aclose()
        return plain, asked

    plain, asked = asyncio.run(go())
    assert '"usage"' not in plain and '"mm"' not in plain
    events = [json.loads(ln[6:]) for ln in asked.splitlines()
              if ln.startswith("data: ") and ln != "data: [DONE]"]
    assert events[-1]["choices"] == [] and "usage" in events[-1] and "mm" in events[-1]
    assert events[-2]["choices"][0]["finish_reason"] == "length"
    assert asked.rstrip().endswith("data: [DONE]")


def test_non_streaming_image_response_carries_usage_and_mm():
    rig = make_app()
    r = post(rig, image_body([image_data_url(A)]))
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["usage"]["prompt_tokens_details"] == {"cached_tokens": 0}
    assert d["mm"]["tiles"] == 5 and d["mm"]["image_cache_misses"] == 1
    assert set(d["timings"]) == {"queue_ms", "prefill_ms", "decode_ms"}
    assert d["choices"][0]["message"]["content"]


# ---------------------------------------------------------------------------
# what the answer depends on
# ---------------------------------------------------------------------------


def _texts(rig, specs, **kw):
    results, *_ = drive(rig, specs, **kw)
    assert all(r.outcome == Outcome.COMPLETED for r in results), [r.error for r in results]
    return [r.text for r in results]


REFERENCE_SPECS = [
    ("a", lambda i: spec(i, "What is in this picture?", [A])),
    ("b", lambda i: spec(i, "What is in this picture?", [B])),
    ("a_text_first", lambda i: spec(i, "What is in this picture?", [A], position="text_first")),
    ("a_system", lambda i: spec(i, "What is in this picture?", [A], system="Be brief.")),
    ("a_then_b", lambda i: spec(i, "Compare.", [A, B])),
    ("b_then_a", lambda i: spec(i, "Compare.", [B, A])),
    ("a_default_edge", lambda i: spec(i, "What is in this picture?", [A], edge=None)),
    ("text", lambda i: spec(i, "What is in this picture?")),
]


@pytest.fixture(scope="module")
def reference_texts():
    """Each request alone, both caches off, whole-prompt prefill."""
    out = {}
    for name, make in REFERENCE_SPECS:
        rig = make_app(prefix_cache=False, image_cache_bytes=0, max_prefill_tokens=4096)
        out[name] = _texts(rig, [make(0)])[0]
    return out


def test_the_answer_depends_on_image_order_position_and_settings(reference_texts):
    assert len(set(reference_texts.values())) == len(reference_texts), reference_texts


@pytest.mark.parametrize("cfg", [
    dict(max_prefill_tokens=64),
    dict(max_prefill_tokens=100, chunk_to_block_boundary=False),
    dict(max_prefill_tokens=512, max_encode_tiles_per_step=2),
    dict(prefix_cache=False, image_cache_bytes=0),
    dict(prefix_cache=True, image_cache_bytes=0),
    dict(prefix_cache=False),
    dict(lazy_image_encode=True),
    dict(max_batch_size=2, max_prefill_tokens=64, max_encode_tiles_per_step=1),
])
@pytest.mark.parametrize("concurrent", [False, True])
def test_same_tokens_under_every_server_configuration(reference_texts, cfg, concurrent):
    """CPU counterpart of gate G3: chunk size, batching, both caches on and
    off, lazy mode and the tile budget never change a request's tokens."""
    rig = make_app(**cfg)
    specs = [make(i) for i, (_, make) in enumerate(REFERENCE_SPECS)]
    # Twice, so the second pass runs against warm caches.
    got = _texts(rig, specs + specs, concurrent=concurrent)
    want = [reference_texts[name] for name, _ in REFERENCE_SPECS]
    assert got == want + want
    assert rig.sched.image_cache.bytes_pinned == 0 and not rig.sched.encoding
    rig.prefix and rig.prefix.clear()
    assert rig.alloc.num_used == 0


@pytest.mark.parametrize("num_blocks", [66, 68, 70])
def test_forced_preemption_over_http_keeps_the_answer(num_blocks):
    """A pool that holds two image prompts but not their decode growth: one
    request is preempted mid-decode and recomputes its image prefix."""
    specs = [spec(i, "What is in this picture?", [img], max_tokens=120)
             for i, img in enumerate([A, B])]
    want = [_texts(make_app(prefix_cache=False), [s])[0] for s in specs]
    rig = make_app(num_blocks=num_blocks, prefix_cache=False, max_prefill_tokens=64)
    got = _texts(rig, specs, concurrent=True)
    assert got == want
    assert rig.sched.preemption.total > 0, "the rig did not force a preemption"
    assert rig.alloc.num_used == 0 and rig.sched.image_cache.bytes_pinned == 0


# ---------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------


def test_preprocessing_runs_in_the_thread_pool_not_on_the_event_loop():
    rig = make_app()
    drive(rig, [spec(0, "q", [A])])
    assert rig.proc.calls and all(c["thread"].startswith("mm-preprocess") for c in rig.proc.calls)
    assert threading.current_thread().name == "MainThread"


def test_tile_budget_spreads_one_image_over_several_steps():
    rig = make_app(max_encode_tiles_per_step=2, image_cache_bytes=0, prefix_cache=False)
    results, metrics, *_ = drive(rig, [spec(0, "q", [A]), spec(1, "text only")], concurrent=True)
    assert all(r.outcome == Outcome.COMPLETED for r in results)
    assert rig.vision.calls == [2, 2, 1]
    assert metrics["multimodal"]["max_encode_tiles_per_step"] == 2
    assert results[0].server_mm["tiles_encoded"] == 5


def test_no_cap_encodes_tiles_of_concurrent_requests_in_one_call():
    rig = make_app(image_cache_bytes=0, prefix_cache=False)

    async def go():
        # Hold the loop until both requests are queued, so one step sees both.
        from serving.scheduler.encode_stage import RequestImage
        from serving.scheduler.scheduler import Request
        for i, data in enumerate([A, B]):
            info = rig.rt.inspect(data, EDGE)
            pixels, _ = rig.rt.preprocess(data, info)
            ids = P.build_chat_virtual_ids([("user", [P.ImagePart(0), "q"])],
                                           [(info.grid, info.key)], rig.tok.encode_text)
            rig.sched.add_request(Request(f"r{i}", ids, max_tokens=2, ignore_eos=True,
                                          images=[RequestImage(info.key, 5, pixels)]))
        rig.sched.run_until_idle()

    asyncio.run(go())
    assert rig.vision.calls == [10]
    rig.sched.executor.max_encode_batch_tiles = 4
    asyncio.run(go())
    assert rig.vision.calls == [10, 4, 4, 2]


def test_late_pixels_when_the_servers_guess_was_wrong():
    """The server skips preprocessing when it expects a hit. Force a wrong
    guess: the scheduler asks for pixels and the request still completes."""
    rig = make_app(image_cache_bytes=0, prefix_cache=False)
    want = _texts(make_app(image_cache_bytes=0, prefix_cache=False), [spec(0, "q", [A])])[0]
    rig.sched.encode_stage.needs_pixels = lambda *a, **k: False
    results, metrics, *_ = drive(rig, [spec(0, "q", [A])])
    assert results[0].outcome == Outcome.COMPLETED and results[0].text == want
    pre = metrics["multimodal"]["preprocess"]
    assert pre["late_preprocess_total"] == 1 and pre["images_preprocessed_total"] == 1
    assert results[0].server_mm["preprocess_ms"] > 0
    assert metrics["multimodal"]["late_pixel_requests_total"] == 1


def test_late_preprocessing_failure_fails_the_request_not_the_server():
    rig = make_app(image_cache_bytes=0, prefix_cache=False)
    rig.sched.encode_stage.needs_pixels = lambda *a, **k: False

    def boom(data, info):
        raise RuntimeError("decoder exploded")

    rig.rt.preprocess = boom
    r = post(rig, image_body([image_data_url(A)]))
    assert r.status_code == 500 and "image preprocessing failed" in r.json()["error"]["message"]
    assert rig.app.state.scheduler_loop.healthy
    assert not rig.sched.encoding and not rig.sched.encode_stage.jobs


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------


def _err(rig, body, status, needle):
    r = post(rig, body)
    assert r.status_code == status, (r.status_code, r.text)
    assert needle in r.json()["error"]["message"], r.text
    assert not rig.sched.has_work and rig.alloc.num_used == 0
    return r


def test_bad_image_input_gets_a_clear_4xx():
    ok = image_data_url(A)
    _err(make_app(), image_body(["https://example.com/cat.png"]), 400, "does not fetch remote")
    _err(make_app(), image_body(["data:image/png;base64,!!!!"]), 400, "not valid base64")
    _err(make_app(), image_body([image_data_url(b"hello world", "image/png")]), 400,
         "could not read the image")
    _err(make_app(), image_body([image_data_url(png_bytes(1, fmt="GIF"), "image/gif")]), 415,
         "unsupported image format")
    _err(make_app(max_image_bytes=100), image_body([ok]), 413, "byte limit")
    _err(make_app(max_images=1), image_body([ok, image_data_url(B)]), 400, "at most 1 image")
    _err(make_app(), image_body([ok], longest_edge=64, mm_processor_kwargs=None), 400,
         "longest_edge must be between")
    _err(make_app(), image_body([ok], mm_processor_kwargs={"do_image_splitting": False}), 400,
         "unsupported mm_processor_kwargs")
    _err(make_app(max_prompt_tokens=300), image_body([ok]), 413, "image positions")
    _err(make_app(), image_body([ok], text="what is <image> ?"), 400, "image placeholder")
    _err(make_app(multimodal=False), image_body([ok]), 400, "does not accept images")

    body = image_body([ok])
    body["messages"][0]["content"].append({"type": "audio", "audio": "x"})
    _err(make_app(), body, 400, "unsupported content part type")
    body = image_body([ok])
    body["messages"][0]["content"][0] = {"type": "image_url"}
    _err(make_app(), body, 400, "needs an \"image_url\" field")

    rig = make_app()
    assert rig.rt.snapshot()["image_requests_rejected_total"] == 0
    post(rig, image_body(["https://example.com/cat.png"]))
    assert rig.rt.snapshot()["image_requests_rejected_total"] == 1


def test_image_requests_are_refused_where_they_are_out_of_scope():
    rig = make_app()

    async def go():
        async with client_for(rig) as c:
            body = image_body([image_data_url(A)])
            prefill = await c.post("/v1/pd/prefill", json=body)
            decode = await c.post("/v1/pd/decode", json={
                "prompt_ids": [1, -5, 3], "first_token": 4, "kv": {}})
        await rig.app.state.scheduler_loop.aclose()
        return prefill, decode

    prefill, decode = asyncio.run(go())
    assert prefill.status_code == 400 and "disaggregation" in prefill.json()["error"]["message"]
    assert decode.status_code == 400 and "disaggregation" in decode.json()["error"]["message"]

    rig = make_app()
    rig.sched.executor.supports_images = False          # what the TP executor reports
    r = post(rig, image_body([image_data_url(A)]))
    assert r.status_code == 400 and "tensor-parallel" in r.json()["error"]["message"]


def test_text_parts_without_images_take_the_text_path():
    rig = make_app()
    as_parts = {"model": "m", "max_tokens": 3, "ignore_eos": True, "stream": False,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "hello "}, {"type": "text", "text": "there"}]}]}
    as_string = dict(as_parts, messages=[{"role": "user", "content": "hello there"}])

    async def go():
        async with client_for(rig) as c:
            a = (await c.post("/v1/chat/completions", json=as_parts)).json()
            b = (await c.post("/v1/chat/completions", json=as_string)).json()
        await rig.app.state.scheduler_loop.aclose()
        return a, b

    a, b = asyncio.run(go())
    assert a["choices"][0]["message"]["content"] == b["choices"][0]["message"]["content"]
    assert "mm" not in a and "mm" not in b
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        assert a["usage"][key] == b["usage"][key]
    # Same ids, so the second request reuses the first one's cached prefix.
    assert b["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
    assert rig.rt.snapshot()["images_inspected_total"] == 0


def test_return_token_ids_is_opt_in_and_non_streaming():
    rig = make_app()

    async def go():
        async with client_for(rig) as c:
            base = {"model": "m", "max_tokens": 4, "ignore_eos": True, "stream": False,
                    "messages": [{"role": "user", "content": "hello"}]}
            plain = (await c.post("/v1/chat/completions", json=base)).json()
            asked = (await c.post("/v1/chat/completions",
                                  json=dict(base, return_token_ids=True))).json()
        await rig.app.state.scheduler_loop.aclose()
        return plain, asked

    plain, asked = asyncio.run(go())
    assert "token_ids" not in plain["choices"][0]
    ids = asked["choices"][0]["token_ids"]
    assert len(ids) == 4 and all(isinstance(t, int) for t in ids)
    assert rig.tok.decode(ids) == asked["choices"][0]["message"]["content"]
