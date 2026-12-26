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
