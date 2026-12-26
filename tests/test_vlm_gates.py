"""
The pass rules of the GPU gate scripts (scripts/vlm/g2_gate.py, g3_gate.py),
checked on CPU with hand-made rows. The scripts themselves need a GPU and the
weights; their decision logic does not, and a gate whose rule is wrong passes
or fails for the wrong reason.
"""

import importlib.util
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "vlm"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


g2 = load("g2_gate")
g3 = load("g3_gate")


def rows(n=20, length=64):
    out = []
    for i in range(n):
        ref = [(i * 7 + k) % 500 for k in range(length)]
        out.append({"pair_id": f"p{i:02d}", "ref_output_ids": list(ref),
                    "our_output_ids": list(ref), "teacher_forced_top1": list(ref),
                    "fp32_margin": [1.0] * length})
    return out


def test_g2_primary_rule():
    v = g2.judge(rows())
    assert v["pass"] and v["primary_pass"] and v["rule_used"] == "primary"
    assert v["fallback"]["positions"] == 1280 and v["fallback"]["agreement"] == 1.0
    assert not g2.judge([])["pass"], "an empty gate must not pass"


def test_g2_fallback_accepts_near_ties_only():
    r = rows()
    # Free-running output diverged, but under teacher forcing only 3 positions
    # differ and all three are near-ties in fp32.
    r[0]["our_output_ids"][10:] = [999] * 54
    for pair, pos in [(0, 10), (3, 20), (7, 63)]:
        r[pair]["teacher_forced_top1"][pos] = 999
        r[pair]["fp32_margin"][pos] = 0.01
    v = g2.judge(r)
    assert not v["primary_pass"] and v["pass"] and v["rule_used"] == "fallback"
    assert v["fallback"]["disagreements"] == 3

    r[3]["fp32_margin"][20] = 0.05                 # not strictly below the threshold
    assert not g2.judge(r)["pass"]
    r[3]["fp32_margin"][20] = None                 # margin unknown: not a near-tie
    v = g2.judge(r)
    assert not v["pass"] and v["fallback"]["disagreements_not_near_tie"] == 1


def test_g2_fallback_needs_every_first_token_and_99_percent():
    r = rows()
    r[5]["our_output_ids"][0] = 999
    r[5]["teacher_forced_top1"][0] = 999
    r[5]["fp32_margin"][0] = 0.001
    assert not g2.judge(r)["pass"], "a first-token mismatch fails even as a near-tie"

    r = rows()
    for k in range(13):                            # 13 of 1280 = 1.02% disagree
        r[k]["our_output_ids"][5] = 999
        r[k]["teacher_forced_top1"][5] = 999
        r[k]["fp32_margin"][5] = 0.001
    v = g2.judge(r)
    assert v["fallback"]["agreement"] < 0.99 and not v["pass"]
    r[12]["teacher_forced_top1"][5] = r[12]["ref_output_ids"][5]
    r[12]["our_output_ids"][5] = r[12]["ref_output_ids"][5]    # 12 of 1280 = 0.94%
    assert g2.judge(r)["pass"]


def test_g2_fp32_margins_are_valid_only_while_the_two_references_agree():
    ref16 = {"output_ids": [1, 2, 3, 4, 5]}
    ref32 = {"output_ids": [1, 2, 9, 9, 9], "top2_margin": [0.5, 0.4, 0.01, 0.3, 0.2]}
    assert g2.fp32_margins_along_reference(ref16, ref32) == [0.5, 0.4, 0.01, None, None]
    assert g2.fp32_margins_along_reference(ref16, None) == [None] * 5
    same = {"output_ids": [1, 2, 3, 4, 5], "top2_margin": [1, 2, 3, 4, 5]}
    assert g2.fp32_margins_along_reference(ref16, same) == [1, 2, 3, 4, 5]


def test_g2_virtual_ids_and_swap_partner():
    ids = [1, 49190, 49190, 7, 49190, 2]
    v = g2.to_virtual(ids, key=12345)
    assert [t for t in v if t >= 0] == [1, 7, 2] and len({t for t in v if t < 0}) == 3
    from serving.multimodal import virtual_ids as vids

    assert [vids.decode(t) for t in v if t < 0] == [(12345, 0), (12345, 1), (12345, 2)]
    assert g2.swap_partner(0, [13, 5, 13], ["a", "b", "c"]) == 2
    assert g2.swap_partner(1, [13, 5, 13], ["a", "b", "c"]) is None
    assert g2.swap_partner(0, [13, 13], ["a", "a"]) is None


def test_g3_compare_counts_missing_and_different_answers():
    base = {"p0": [1, 2, 3], "p1": [4, 5], "text0": [6]}
    assert g3.compare(base, {k: list(v) for k, v in base.items()})["pass"]
    v = g3.compare(base, {"p0": [1, 2, 4], "p1": None, "text0": [6]})
    assert not v["pass"] and v["identical"] == 1
    assert {m["request"]: m["first_divergence"] for m in v["mismatches"]} == {"p0": 2, "p1": 0}
    assert not g3.compare(base, {"p0": [1, 2], "p1": [4, 5], "text0": [6]})["pass"]


def test_g3_request_bodies_and_configurations():
    body = g3.image_body("smolvlm2", b"\xff\xd8jpeg", "What is this?")
    parts = body["messages"][0]["content"]
    assert [p["type"] for p in parts] == ["image_url", "text"]
    assert parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert body["return_token_ids"] and body["temperature"] == 0.0 and not body["stream"]
    assert body["max_tokens"] == 64

    chunks = {env["SERVING_MAX_PREFILL_TOKENS"] for env, _ in g3.CONFIGS.values()}
    assert {"64", "512", "8192"} <= chunks
    base_env, base_passes = g3.CONFIGS["baseline"]
    assert base_env["SERVING_PREFIX_CACHE"] == "0" and base_env["SERVING_IMAGE_CACHE_BYTES"] == "0"
    assert base_passes == ("seq",) and next(iter(g3.CONFIGS)) == "baseline"
    assert g3.CONFIGS["lazy"][0]["SERVING_IMAGE_CACHE_LAZY"] == "1"
    assert any("all" in passes for _, passes in g3.CONFIGS.values())
    # The configuration that must show lazy skips: lazy mode and the prefix
    # cache on, the image cache off, and a repeat of the same prompts.
    env, passes = g3.CONFIGS[g3.LAZY_CONFIG]
    assert env["SERVING_IMAGE_CACHE_LAZY"] == "1" and env["SERVING_PREFIX_CACHE"] == "1"
    assert env["SERVING_IMAGE_CACHE_BYTES"] == "0" and len(passes) >= 2


# --------------------------------------------------------------------------- #
# G3's rule: identical, or first differing at a measured near-tie (V-021)
# --------------------------------------------------------------------------- #

def measurement(top_ids, top_logits):
    return {"top_ids": list(top_ids), "top_logits": list(top_logits),
            "margin": round(top_logits[0] - top_logits[1], 5), "forced_reproduced": "2/2"}


def g3_verdict(got, measurements, refs32=None, base=None):
    base = base or {"p0": [1, 2, 3, 4], "text0": [6, 7]}
    return g3.apply_rule(g3.compare(base, got), measurements, refs32)


def test_g3_identical_needs_no_measurement_and_keeps_the_strict_count():
    v = g3_verdict({"p0": [1, 2, 3, 4], "text0": [6, 7]}, {})
    assert v["pass"] and v["strict_pass"] and v["identical"] == 2
    assert v["near_tie_accepted"] == 0 and v["not_near_tie"] == 0


def test_g3_accepts_a_difference_only_at_a_measured_near_tie():
    got = {"p0": [1, 2, 9, 9], "text0": [6, 7]}
    near = {"p0@2": measurement([3, 9, 50, 51, 52], [10.0, 9.99, 5.0, 4.0, 3.0])}
    v = g3_verdict(got, near)
    assert v["pass"] and not v["strict_pass"], "the strict reading must stay visible"
    assert (v["identical"], v["near_tie_accepted"], v["not_near_tie"]) == (1, 1, 0)
    j = v["mismatches"][0]["judgement"]
    assert j["near_tie"] and j["margin"] == 0.01 and j["top2_ids"] == [3, 9]
    assert j["got_token_in_top2"] and j["baseline_token_in_top2"]

    # Which of the two leads does not matter: in-process rounding may side with either.
    assert g3_verdict(got, {"p0@2": measurement([9, 3, 50], [10.0, 9.99, 5.0])})["pass"]

    # A clear margin is a real difference.
    v = g3_verdict(got, {"p0@2": measurement([3, 9, 50], [10.0, 9.0, 5.0])})
    assert not v["pass"] and v["not_near_tie"] == 1
    # Exactly at the threshold is not below it.
    assert not g3_verdict(got, {"p0@2": measurement([3, 9, 50], [10.0, 9.95, 5.0])})["pass"]


def test_g3_a_tiny_margin_does_not_excuse_a_token_outside_the_top_two():
    got = {"p0": [1, 2, 9, 9], "text0": [6, 7]}
    # The model is torn between 3 and 50; the run produced 9, which is neither.
    v = g3_verdict(got, {"p0@2": measurement([3, 50, 9], [10.0, 9.999, 2.0])})
    j = v["mismatches"][0]["judgement"]
    assert not v["pass"] and not j["near_tie"] and not j["got_token_in_top2"]
    assert j["margin"] < g3.NEAR_TIE_MARGIN, "the margin alone would have passed"
    # Nor one where the baseline's own token is not among them: the measurement
    # then does not describe the choice the two runs made.
    v = g3_verdict(got, {"p0@2": measurement([9, 50, 3], [10.0, 9.999, 2.0])})
    assert not v["pass"] and not v["mismatches"][0]["judgement"]["baseline_token_in_top2"]


def test_g3_unmeasured_or_unmeasurable_differences_fail():
    got = {"p0": [1, 2, 9, 9], "text0": [6, 7]}
    assert not g3_verdict(got, {})["pass"], "no measurement: not a near-tie"
    v = g3_verdict(got, {"p0@2": {"error": "the rebuilt prompt has 5 tokens, the server "
                                           "reported 6"}})
    assert not v["pass"] and "not measured" in v["mismatches"][0]["judgement"]["why"]
    # A measurement of another position does not transfer.
    assert not g3_verdict(got, {"p0@1": measurement([3, 9], [1.0, 0.999])})["pass"]

    tie = {"p0@0": measurement([1, 9], [1.0, 0.999]), "p0@3": measurement([4, 9], [1.0, 0.999])}
    missing = g3_verdict({"p0": None, "text0": [6, 7]}, tie)
    assert not missing["pass"] and not g3.measurable(missing["mismatches"][0])
    shorter = g3_verdict({"p0": [1, 2, 3], "text0": [6, 7]}, tie)
    assert not shorter["pass"] and not g3.measurable(shorter["mismatches"][0])


def test_g3_text_requests_are_judged_by_the_same_rule():
    got = {"p0": [1, 2, 3, 4], "text0": [6, 8]}
    assert not g3_verdict(got, {})["pass"]
    v = g3_verdict(got, {"text0@1": measurement([8, 7, 1], [3.0, 2.97, 0.0])})
    assert v["pass"] and v["mismatches"][0]["judgement"]["fp32"]["available"] is False


def test_g3_fp32_reading_is_recorded_but_does_not_decide():
    ref = {"p0": {"output_ids": [1, 2, 9, 4], "top2_margin": [1.0, 1.0, 0.0006, 1.0],
                  "runner_up_ids": [0, 0, 3, 0]}}
    got = {"p0": [1, 2, 9, 9], "text0": [6, 7]}
    v = g3_verdict(got, {"p0@2": measurement([3, 9], [10.0, 9.99])}, ref)
    f = v["mismatches"][0]["judgement"]["fp32"]
    assert f["available"] and f["margin"] == 0.0006 and f["near_tie"]
    assert f["tokens_are_fp32_top2"] and f["fp32_token"] == 9

    # fp32 calls it a tie, our own measurement does not: ours decides.
    v = g3_verdict(got, {"p0@2": measurement([3, 9], [10.0, 9.0])}, ref)
    assert not v["pass"] and v["mismatches"][0]["judgement"]["fp32"]["near_tie"]

    # Valid only while the baseline equals the fp32 output before the position.
    off = {"p0": dict(ref["p0"], output_ids=[1, 5, 9, 4])}
    assert not g3.fp32_reading([1, 2, 3, 4], 9, 2, off["p0"])["available"]
    assert not g3.fp32_reading([1, 2, 3, 4], 9, 7, ref["p0"])["available"]
    assert not g3.fp32_reading([1, 2, 3, 4], 9, 2, None)["available"]


def test_g3_needs_preemption_and_a_lazy_skip_as_well():
    assert g3.gate_pass(True, True, True, True)
    for flags in [(False, True, True, True), (True, False, True, True),
                  (True, True, False, True), (True, True, True, False)]:
        assert not g3.gate_pass(*flags)


def test_g3_measure_position_teacher_forces_through_the_paged_path():
    """The measurement itself, on the tiny CPU model: it must return the logits
    of the position AFTER the forced tokens, through `PagedSession`, with the
    image vectors spliced in."""
    torch = pytest.importorskip("torch")
    from serving.engine_iface.runner import PagedSession, greedy_device
    from tests import mm_rig as R

    st = R.Stack()
    prompt = R.image_prompt(1)
    vectors = {R.image_key(1): st.vision.encode(R.pixels_for(1, 3)).reshape(-1, R.D_MODEL)}

    def session():
        s = PagedSession(st.alloc, st.model, st.backend)
        s.image_token_id = R.IMAGE_TOKEN
        return s

    # Free-running greedy through the same session type: the reference.
    s, out = session(), []
    with torch.inference_mode():
        logits = s.prefill(prompt, image_vectors=vectors)
        for _ in range(6):
            out.append(greedy_device(logits))
            logits = s.decode(out[-1])
    s.free()

    for pos in (0, 3, 5):
        s = session()
        m = g3.measure_position(s, prompt, vectors, out[:pos])
        s.free()
        assert m["top_ids"][0] == out[pos], f"position {pos}: wrong logits were read"
        assert m["forced_reproduced"] == f"{pos}/{pos}"
        assert m["margin"] == pytest.approx(m["top_logits"][0] - m["top_logits"][1], abs=1e-4)
        assert m["margin"] >= 0 and len(m["top_ids"]) == g3.TOP_K
    assert st.alloc.num_used == 0

    # Forcing a token the model would not have chosen changes what follows,
    # and is counted as not reproduced.
    s = session()
    other = (out[0] + 1) % (R.IMAGE_TOKEN - 1)
    m = g3.measure_position(s, prompt, vectors, [other, out[1]])
    s.free()
    assert m["forced_reproduced"] in ("0/2", "1/2")

    # Different image vectors give different logits: the splice is real.
    s = session()
    swapped = {R.image_key(1): st.vision.encode(R.pixels_for(2, 3)).reshape(-1, R.D_MODEL)}
    m2 = g3.measure_position(s, prompt, swapped, [])
    s.free()
    s = session()
    m1 = g3.measure_position(s, prompt, vectors, [])
    s.free()
    assert m1["top_logits"] != m2["top_logits"]


@pytest.mark.parametrize("image_cache_bytes, lazy_expected", [(0, True), (1 << 20, False)])
def test_g3_lazy_configuration_takes_the_lazy_path(image_cache_bytes, lazy_expected):
    """
    Why `lazy_no_image_cache` exists (FINDINGS V-021). A repeated prompt with
    the prefix cache and lazy mode on skips the encoder lazily only when the
    image cache does NOT hold the image: a hit is taken first. Real scheduler,
    fake model.
    """
    pytest.importorskip("torch")
    from tests import mm_rig as R

    st = R.Stack(prefix_cache=True, lazy_image_encode=True,
                 image_cache_bytes=image_cache_bytes)
    # 20 question tokens after the image: more than one 16-token block.
    prompt = R.image_prompt(1, question=tuple(range(10, 30)))
    st.add("first", prompt, [R.make_image(1)])
    first = st.run()["first"]
    tiles = st.vision.tiles
    st.add("again", prompt, [R.make_image(1)])
    assert st.run()["again"] == first
    snap = st.sched.encode_stage.snapshot()
    assert st.vision.tiles == tiles, "the repeat encoded the image again"
    assert (snap["lazy_skips_total"] > 0) is lazy_expected
    if not lazy_expected:
        assert st.image_cache.stats().hits == 1
    st.leak_check()


def test_decode_matches_virtual_id_module():
    pytest.importorskip("torch")
    assert g2.IMAGE_TOKEN_ID == 49190 and g2.NEAR_TIE_MARGIN == 0.05 and g2.MIN_AGREEMENT == 0.99


def test_g2_a_tie_in_the_reference_itself_is_a_near_tie():
    # FINDINGS V-018: the fp16 reference's top two logits were exactly equal at
    # the one position where we differed, while the fp32 margin there was 0.061.
    r = rows()
    r[0]["teacher_forced_top1"][7] = -1
    r[0]["our_output_ids"][7] = -1
    r[0]["fp32_margin"][7] = 0.061
    assert not g2.judge(r)["pass"]
    r[0]["ref_margin"] = [1.0] * len(r[0]["ref_output_ids"])
    assert not g2.judge(r)["pass"], "a decided reference does not excuse the difference"
    r[0]["ref_margin"][7] = 0.0
    v = g2.judge(r)
    assert v["pass"] and v["rule_used"] == "fallback"
    assert v["disagreement_detail"][0]["ref_margin"] == 0.0


# --------------------------------------------------------------------------- #
# G3 against the real HTTP app (fake model): the in-process rebuild of a
# request, and the configuration that must take the lazy path
# --------------------------------------------------------------------------- #

def _http_rig(monkeypatch, **kw):
    pytest.importorskip("torch")
    pytest.importorskip("httpx")
    pytest.importorskip("PIL")
    from types import SimpleNamespace

    from tests import test_mm_server as S

    # `PagedSession` reads the placeholder id from the model's profile.
    monkeypatch.setattr(S.MODEL, "profile",
                        SimpleNamespace(image_token_id=S.SMOL_IMAGE_TOKEN), raising=False)
    return S, S.make_app(**kw)


def _send(S, rig, bodies: dict[str, dict]):
    """Each body, one at a time; returns (request id -> response JSON, /metrics)."""
    import asyncio

    async def go():
        out = {}
        async with S.client_for(rig) as c:
            for rid, body in bodies.items():
                r = await c.post("/v1/chat/completions", json=body)
                assert r.status_code == 200, r.text
                out[rid] = r.json()
            metrics = (await c.get("/metrics")).json()
        await rig.app.state.scheduler_loop.aclose()
        return out, metrics

    return asyncio.run(go())


def test_g3_in_process_rebuild_reproduces_what_the_server_computed(monkeypatch):
    """
    The margin is only worth something if the in-process run is the request the
    server ran. Here the server is the real app in the baseline configuration
    (whole-prompt prefill, caches off, one request at a time) and the gate's
    `InProcess` methods rebuild each request from the same bytes: the prompt
    must have the length the server reported, and at every position the top
    token must be the token the server produced.
    """
    S, rig = _http_rig(monkeypatch, prefix_cache=False, image_cache_bytes=0,
                       max_prefill_tokens=8192)
    from tests.test_preemption import DTYPE

    png, question, text = S.png_bytes(3), "What is this?", "Name three colours."
    bodies = {"p0": g3.image_body("smolvlm2", png, question),
              "text0": g3.text_body("smolvlm2", text)}
    answers, _ = _send(S, rig, bodies)
    baseline = {rid: a["choices"][0]["token_ids"] for rid, a in answers.items()}
    served = {rid: a["usage"]["prompt_tokens"] for rid, a in answers.items()}
    assert len(baseline["p0"]) == g3.MAX_NEW_TOKENS

    class Rebuilt(g3.InProcess):
        def __init__(self):                      # the rig's fakes instead of real weights
            import torch

            self.torch, self.model, self.tok = torch, S.MODEL, rig.tok
            self.alloc = S.BlockAllocator(num_blocks=256, block_size=16)
            self.backend = S.PagedTorchBackend(
                num_layers=S.N_LAYERS, num_blocks=256, block_size=16,
                n_kv_heads=S.N_KV_HEADS, n_heads=S.N_HEADS, head_dim=S.HEAD_DIM,
                device="cpu", dtype=DTYPE)
            self._vision, self._mm, self.load_seconds = rig.vision, rig.rt, 0.0

    ours = Rebuilt()
    ids, vectors = ours.image_inputs(png, question)
    text_ids, none = ours.text_inputs(text)
    assert len(ids) == served["p0"] and len(text_ids) == served["text0"] and none is None
    for rid, prompt, vec in (("p0", ids, vectors), ("text0", text_ids, None)):
        for pos in (0, 1, 7, len(baseline[rid]) - 1):
            m = ours.measure(prompt, vec, baseline[rid][:pos])
            assert m["top_ids"][0] == baseline[rid][pos], f"{rid} position {pos}"
            assert m["forced_reproduced"] == f"{pos}/{pos}"
    assert ours.alloc.num_used == 0

    # `measure_all` with that object: a real difference is measured, a prompt
    # whose length the server contradicts is refused, a failure is recorded.
    monkeypatch.setattr(g3, "InProcess", lambda args: ours)
    inputs = {"p0": {"kind": "image", "jpeg": png, "question": question},
              "text0": {"kind": "text", "prompt": text},
              "broken": {"kind": "image", "jpeg": b"not an image", "question": question}}
    base = dict(baseline, broken=[1, 2, 3])
    wanted = {g3.measure_key("p0", 5): ("p0", 5), g3.measure_key("text0", 2): ("text0", 2),
              g3.measure_key("broken", 1): ("broken", 1)}
    got = g3.measure_all(None, wanted, base, inputs, served)["measurements"]
    assert got["p0@5"]["top_ids"][0] == baseline["p0"][5]
    assert got["p0@5"]["prompt_tokens"] == served["p0"]
    assert got["text0@2"]["top_ids"][0] == baseline["text0"][2]
    assert "error" in got["broken@1"]
    wrong_len = g3.measure_all(None, {"p0@5": ("p0", 5)}, base, inputs,
                               {"p0": served["p0"] + 1})["measurements"]
    assert "the server reported" in wrong_len["p0@5"]["error"]
    # ...and the rule turns either of those into a failure.
    row = {"request": "p0", "first_divergence": 5, "missing": False,
           "want": baseline["p0"], "got": [*baseline["p0"][:5], 63, *baseline["p0"][6:]]}
    assert not g3.judge_mismatch(row, wrong_len["p0@5"])["near_tie"]


@pytest.mark.parametrize("image_cache_bytes, lazy_expected", [(0, True), (64 << 20, False)])
def test_g3_lazy_configuration_over_http(monkeypatch, image_cache_bytes, lazy_expected):
    """The same claim as above through the HTTP layer, which decides whether to
    preprocess at all: with the image cache off the repeat skips preprocessing
    and the encoder (a lazy skip); with it on the repeat is an image-cache hit
    and the lazy counter stays at zero, which is what the first G3 run showed."""
    S, rig = _http_rig(monkeypatch, prefix_cache=True, image_cache_bytes=image_cache_bytes,
                       lazy_image_encode=True)
    body = g3.image_body("smolvlm2", S.png_bytes(4), "What is in this picture?")
    answers, metrics = _send(S, rig, {"first": body, "again": body})
    ids = [a["choices"][0]["token_ids"] for a in answers.values()]
    assert ids[0] == ids[1]
    mm = metrics["multimodal"]
    assert (mm["lazy_skips_total"] > 0) is lazy_expected
    assert mm["preprocess"]["preprocess_skipped_total"] == 1
    assert mm["tiles_encoded_total"] == answers["first"]["mm"]["tiles_encoded"] > 0
    assert mm["image_cache"]["hits_total"] == (0 if lazy_expected else 1)


# --------------------------------------------------------------------------- #
# G3's whole run, with the server and the model replaced by scripted fakes
# --------------------------------------------------------------------------- #

def _run_g3(tmp_path, monkeypatch, *, flips=(), margin=0.01, lazy_skips=3, preemptions=24,
            measure_error=None):
    """
    `flips`: (config name, pass number, request id, position) whose token the
    fake server changes. Every changed token becomes 9; the fake measurement
    reports top ids [baseline token, 9] with `margin`.
    """
    import json
    from types import SimpleNamespace

    images = tmp_path / "images"
    images.mkdir()
    pairs = [{"pair_id": f"p{i:02d}", "file_name": f"{i}.jpg", "question": "What is this?"}
             for i in range(2)]
    for p in pairs:
        (images / p["file_name"]).write_bytes(b"jpeg " + p["pair_id"].encode())
    (tmp_path / "pairs.json").write_text(json.dumps({"pairs": pairs}))
    truth = {"p00": [1, 2, 3, 4], "p01": [5, 6, 7, 8]}
    truth.update({f"text{i}": [10 + i, 20 + i] for i in range(len(g3.TEXT_PROMPTS))})
    loaded_while_serving = []
    live = []

    class FakeServer:
        def __init__(self, args, name, env):
            self.name, self.env, self.log_path, self.passes = name, env, "fake.log", 0
            self.prompt_tokens = {}

        def __enter__(self):
            live.append(self.name)
            return self

        def __exit__(self, *exc):
            live.remove(self.name)

        def metrics(self):
            done = self.passes > 0
            lazy = lazy_skips if self.name == g3.LAZY_CONFIG and done else 0
            pre = preemptions if self.name.startswith("preempt") and done else 0
            return {"scheduler": {"preemptions_total": pre}, "allocator": {"num_blocks": 100},
                    "multimodal": {"lazy_skips_total": lazy, "tiles_encoded_total": 10,
                                   "image_cache": {"hits_total": 0, "misses_total": 2}}}

        def run_pass(self, bodies, mode):
            out = {rid: list(truth[rid]) for rid in bodies}
            for cfg, n, rid, pos in flips:
                if cfg == self.name and n == self.passes:
                    out[rid][pos] = 9
            self.prompt_tokens = {rid: 40 for rid in bodies}
            self.passes += 1
            return out

    def fake_measure_all(args, wanted, baseline, inputs, served):
        loaded_while_serving.extend(live)
        assert set(served) == set(truth) and all(v == 40 for v in served.values())
        assert inputs["p00"]["jpeg"] == b"jpeg p00" and inputs["text0"]["kind"] == "text"
        out = {}
        for key, (rid, pos) in wanted.items():
            out[key] = ({"error": measure_error} if measure_error else
                        {"top_ids": [baseline[rid][pos], 9], "top_logits": [5.0, 5.0 - margin],
                         "margin": margin, "forced_reproduced": f"{pos}/{pos}"})
        return {"info": {"positions": len(wanted)}, "measurements": out}

    monkeypatch.setattr(g3, "Server", FakeServer)
    monkeypatch.setattr(g3, "measure_all", fake_measure_all)
    args = SimpleNamespace(
        weights="W", images=str(images), out=str(tmp_path / "out"), g2=None, reference=None,
        reference_fp32=None, position_ids="arange", pairs=str(tmp_path / "pairs.json"),
        model="smolvlm2", port=1, preempt_kv_blocks=[640, 480], device="cpu")
    code = g3.run(args)
    result = json.loads((tmp_path / "out" / "g3_gate.json").read_text())
    assert not loaded_while_serving, "the in-process model was loaded while a server was up"
    return code, result


def test_g3_run_identical_everywhere_passes_without_measuring(tmp_path, monkeypatch):
    code, r = _run_g3(tmp_path, monkeypatch)
    assert code == 0 and r["pass"] and r["strict_invariance_pass"] and r["invariance_pass"]
    assert r["near_tie_measurement"]["measurements"] == {}
    assert r["preemption_forced"] and r["lazy_exercised"] and r["lazy_skips"] == 3
    assert "preempt_640" in r["configs"] and "preempt_480" not in r["configs"]
    assert r["rule"]["near_tie_margin"] == 0.05


def test_g3_run_accepts_near_ties_and_shows_the_strict_count(tmp_path, monkeypatch):
    flips = [("chunk64", 0, "p00", 2), ("batched", 0, "text2", 1), (g3.LAZY_CONFIG, 2, "p00", 2)]
    code, r = _run_g3(tmp_path, monkeypatch, flips=flips)
    assert code == 0 and r["pass"] and r["invariance_pass"]
    assert not r["strict_invariance_pass"]
    c = r["configs"]["chunk64"]
    assert c["pass"] and not c["strict_pass"]
    p = c["passes"][0]
    assert (p["identical"], p["requests"], p["near_tie_accepted"], p["not_near_tie"]) == \
        (11, 12, 1, 0)
    assert p["mismatches"][0]["judgement"]["top2_ids"] == [3, 9]
    assert r["configs"]["batched"]["passes"][0]["mismatches"][0]["request"] == "text2"
    # One measurement per (request, position), however many passes hit it.
    assert sorted(r["near_tie_measurement"]["measurements"]) == ["p00@2", "text2@1"]
    assert r["configs"]["baseline"]["strict_pass"]


def test_g3_run_fails_on_a_real_difference_or_an_unmeasured_one(tmp_path, monkeypatch):
    flips = [("caches_on", 1, "p01", 0)]
    code, r = _run_g3(tmp_path, monkeypatch, flips=flips, margin=0.4)
    assert code == 1 and not r["pass"] and not r["invariance_pass"]
    assert r["configs"]["caches_on"]["passes"][1]["not_near_tie"] == 1
    assert r["configs"]["caches_on"]["passes"][0]["pass"]

    (tmp_path / "b").mkdir()
    code, r = _run_g3(tmp_path / "b", monkeypatch, flips=flips,
                      measure_error="in-process model could not be loaded")
    assert code == 1 and not r["pass"]


def test_g3_run_fails_when_lazy_mode_or_preemption_never_happened(tmp_path, monkeypatch):
    code, r = _run_g3(tmp_path, monkeypatch, lazy_skips=0)
    assert code == 1 and not r["pass"] and not r["lazy_exercised"]
    assert r["invariance_pass"] and r["preemption_forced"]

    (tmp_path / "b").mkdir()
    code, r = _run_g3(tmp_path / "b", monkeypatch, preemptions=0)
    assert code == 1 and not r["pass"] and not r["preemption_forced"] and r["lazy_exercised"]
    assert {"preempt_640", "preempt_480"} <= set(r["configs"])
