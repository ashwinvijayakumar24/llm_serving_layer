"""
Phase 0.6: on-device sampling.

    python3 -m pytest tests/test_sampling.py -q
"""

from __future__ import annotations

import pytest
import torch

from serving.sampling import GREEDY, SamplingParams, _filter, sample
from serving.scheduler.scheduler import Request
from tests.test_preemption import PROMPTS, TinyPagedModel, make_stack


def test_all_greedy_is_plain_argmax():
    logits = torch.randn(5, 100)
    assert sample(logits, None) == torch.argmax(logits, -1).tolist()
    assert sample(logits, [GREEDY] * 5) == torch.argmax(logits, -1).tolist()


def test_top_k_one_is_greedy_at_any_temperature():
    logits = torch.randn(3, 50)
    p = SamplingParams(temperature=5.0, top_k=1)
    assert p.is_greedy
    assert sample(logits, [p] * 3) == torch.argmax(logits, -1).tolist()


def test_mixed_batch_keeps_greedy_rows_exact():
    logits = torch.randn(4, 64)
    params = [GREEDY, SamplingParams(temperature=1.0, seed=1), GREEDY,
              SamplingParams(temperature=1.0, seed=2)]
    out = sample(logits, params, [0, 0, 0, 0])
    ref = torch.argmax(logits, -1).tolist()
    assert out[0] == ref[0] and out[2] == ref[2]


def test_empirical_distribution_matches_softmax():
    torch.manual_seed(0)
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    p = SamplingParams(temperature=1.0)
    g = torch.Generator().manual_seed(123)
    n = 20000
    counts = torch.zeros(4)
    for _ in range(n):
        counts[sample(logits, [p], [0], g)[0]] += 1
    want = torch.softmax(logits[0], 0)
    assert torch.allclose(counts / n, want, atol=0.015), (counts / n, want)


def test_temperature_sharpens():
    logits = torch.tensor([[2.0, 1.0, 0.0]])
    hot = _filter(logits.clone(), [SamplingParams(temperature=2.0)])
    cold = _filter(logits.clone(), [SamplingParams(temperature=0.5)])
    assert cold[0, 0] > hot[0, 0]


def test_top_k_masks_everything_outside_k():
    logits = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0]])
    probs = _filter(logits, [SamplingParams(temperature=1.0, top_k=2)])
    assert (probs[0, 2:] == 0).all() and probs[0, :2].sum() == pytest.approx(1.0)


def test_top_p_keeps_the_smallest_nucleus():
    # softmax of these at T=1 is roughly [0.64, 0.24, 0.09, 0.03]
    logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]])
    probs = _filter(logits, [SamplingParams(temperature=1.0, top_p=0.8)])
    assert probs[0, 0] > 0 and probs[0, 1] > 0      # 0.64 < 0.8, so the 2nd is needed
    assert probs[0, 2] == 0 and probs[0, 3] == 0
    tiny = _filter(logits, [SamplingParams(temperature=1.0, top_p=0.01)])
    assert tiny[0, 0] == pytest.approx(1.0)          # never empty


def test_invalid_params_rejected():
    for bad in ({"temperature": -1}, {"top_p": 0.0}, {"top_p": 1.5}, {"top_k": -1}):
        with pytest.raises(ValueError):
            SamplingParams(**bad)


def _generate(batch_with: dict[str, list[int]], target_seed: int, max_tokens=16):
    model = TinyPagedModel()
    _, _, sched = make_stack(model, 512)
    sp = SamplingParams(temperature=1.0, top_p=0.95, seed=target_seed)
    sched.add_request(Request(request_id="target", prompt_ids=[1, 5, 9, 13],
                              max_tokens=max_tokens, ignore_eos=True, sampling=sp))
    for rid, ids in batch_with.items():
        sched.add_request(Request(request_id=rid, prompt_ids=list(ids), max_tokens=max_tokens,
                                  ignore_eos=True,
                                  sampling=SamplingParams(temperature=0.9)))
    sched.run_until_idle(2000)
    return {r.request_id: r.output_ids for r in sched.finished}["target"]


def test_seeded_request_is_batch_invariant():
    alone = _generate({}, target_seed=7)
    crowded = _generate(PROMPTS, target_seed=7)
    assert alone == crowded, "a seeded request's output depended on its batch-mates"
    other_seed = _generate({}, target_seed=8)
    assert other_seed != alone, "seed has no effect (16 tokens identical across seeds)"


def test_seeded_request_survives_preemption():
    from serving.scheduler.preemption import PreemptionPolicy

    def run(num_blocks):
        model = TinyPagedModel()
        _, _, sched = make_stack(model, num_blocks, preemption_policy=PreemptionPolicy.RECOMPUTE)
        for rid, ids in PROMPTS.items():
            sched.add_request(Request(request_id=rid, prompt_ids=list(ids), max_tokens=24,
                                      ignore_eos=True,
                                      sampling=SamplingParams(temperature=1.0, seed=ord(rid))))
        sched.run_until_idle(4000)
        return {r.request_id: r.output_ids for r in sched.finished}, sched.preemption.total

    roomy, n0 = run(512)
    tight, n1 = run(12)
    assert n0 == 0 and n1 > 0, "rig did not preempt"
    assert roomy == tight, "recompute after preemption changed a seeded sample"


def test_http_rejects_invalid_sampling_and_reports_capability():
    from tests.test_server import body, client_for, make_app, run, shutdown

    app, *_ = make_app()

    async def go():
        async with client_for(app) as c:
            bad = await c.post("/v1/chat/completions", json={**body(stream=False), "top_p": 0})
            neg = await c.post("/v1/chat/completions",
                               json={**body(stream=False), "temperature": -0.5})
            ok = await c.post("/v1/chat/completions",
                              json={**body(stream=False), "temperature": 0.8, "seed": 3})
            health = await c.get("/health")
        await shutdown(app)
        return bad, neg, ok, health

    bad, neg, ok, health = run(go())
    assert bad.status_code == 422 and neg.status_code == 422
    assert ok.status_code == 200
    assert "temperature" in health.json()["capabilities"]["sampling"]
