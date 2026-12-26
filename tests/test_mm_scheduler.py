"""
Image requests through the real scheduler on CPU: virtual ids end to end
(docs/private/VLM_SERVING_PLAN.md section 5, tests 9 and 11, plus the chunked
prefill and batching claims of section 3.4).

Every assertion is exact token equality against a reference that is computed
WITHOUT the scheduler (`reference`, one whole-prompt forward pass and a plain
decode loop). What is real and what is fake is described in tests/mm_rig.py.
"""

from __future__ import annotations

import pytest
import torch

from serving.engine_iface.batch import ScheduledSeq, build_batch_meta
from serving.memory.allocator import AllocationError
from serving.memory.block_table import SequenceBlocks
from serving.multimodal import virtual_ids as vids
from serving.scheduler.preemption import PreemptionPolicy
from serving.scheduler.scheduler import Request, RequestState, Scheduler, SchedulerConfig
from tests.mm_rig import (
    IMAGE_TOKEN,
    PER_TILE,
    FakeVision,
    Stack,
    TinyMMModel,
    image_key,
    image_prompt,
    make_image,
    pixels_for,
)
from tests.test_preemption import BLOCK, DTYPE, VOCAB, TinyPagedModel

MAX_TOKENS = 12


@pytest.fixture(scope="module")
def model():
    return TinyMMModel()


def vectors_for(seed: int, n_tiles: int = 3) -> torch.Tensor:
    return FakeVision().encode(pixels_for(seed, n_tiles)).reshape(n_tiles * PER_TILE, -1)


def reference(model, prompt: list[int], vectors: dict[int, torch.Tensor],
              max_tokens: int = MAX_TOKENS) -> list[int]:
    """
    Greedy output computed with no scheduler, no chunking, no cache and no
    batch assembly for images: the embedding override is built by hand, one
    row per virtual id.
    """
    st = Stack(model)
    blocks = SequenceBlocks(st.alloc, seq_id=0)
    rows, values, tokens = [], [], []
    for pos, t in enumerate(prompt):
        if vids.is_virtual(t):
            h, i = vids.decode(t)
            rows.append(pos)
            values.append(vectors[h][i])
            tokens.append(IMAGE_TOKEN)
        else:
            tokens.append(t)
    out: list[int] = []
    new = tokens
    while len(out) < max_tokens:
        blocks.append(len(new))
        meta = build_batch_meta([ScheduledSeq(blocks=blocks, new_token_ids=new)],
                                device="cpu", page_size=BLOCK)
        kw = {}
        if rows and not out:
            kw = dict(embed_rows=torch.tensor(rows), embed_values=torch.stack(values))
        logits = model.forward_varlen(torch.tensor(new), meta, st.backend, **kw)
        out.append(int(torch.argmax(logits[0])))
        new = [out[-1]]
    blocks.free()
    return out


# ---------------------------------------------------------------------------
# text-only requests are untouched
# ---------------------------------------------------------------------------


def test_text_requests_take_the_old_path_and_give_the_old_output():
    prompts = {"a": [1, 5, 9, 13, 17], "b": [2, 4, 8, 16, 32, 33, 34], "c": [3, 6, 12, 24]}
    st = Stack(TinyMMModel())
    for rid, ids in prompts.items():
        st.add(rid, ids)
    seen_embeds = []
    execute = st.sched.executor.execute
    st.sched.executor.execute = lambda out: (seen_embeds.append(out.has_embeds), execute(out))[1]
    got = st.run()

    plain = Stack(TinyPagedModel())             # the model with NO image arguments at all
    for rid, ids in prompts.items():
        plain.add(rid, ids)
    assert got == plain.run()
    assert not any(seen_embeds)
    assert st.model.spliced_rows == 0 and st.vision.calls == []
    assert not st.sched.encoding and "mm_encoding" not in st.sched.snapshot()
    assert all(r.images is None and r.mm is None for r in st.sched.finished)
    st.leak_check()


# ---------------------------------------------------------------------------
# the splice itself
# ---------------------------------------------------------------------------


def test_image_request_matches_the_hand_built_reference(model):
    prompt = image_prompt(1)
    want = reference(model, prompt, {image_key(1): vectors_for(1)})
    st = Stack(model)
    req = st.add("r", prompt, [make_image(1)])
    assert req.state == RequestState.ENCODING
    assert st.run() == {"r": want}
    assert req.mm.misses == 1 and req.mm.tiles_encoded == 3
    assert st.vision.calls == [3]
    st.leak_check()


def test_output_depends_on_the_image_and_on_tile_order(model):
    want1 = reference(model, image_prompt(1), {image_key(1): vectors_for(1)})
    want2 = reference(model, image_prompt(2), {image_key(2): vectors_for(2)})
    assert want1 != want2, "the rig cannot tell two images apart"
    # The placeholder embedding alone (no splice) is a third answer.
    no_splice = reference(model, [IMAGE_TOKEN if t < 0 else t for t in image_prompt(1)], {})
    assert no_splice != want1
    # Shuffled tiles: same vectors, wrong order.
    shuffled = vectors_for(1).reshape(3, PER_TILE, -1)[[2, 0, 1]].reshape(3 * PER_TILE, -1)
    assert reference(model, image_prompt(1), {image_key(1): shuffled}) != want1

    st = Stack(model)
    st.add("one", image_prompt(1), [make_image(1)])
    st.add("two", image_prompt(2), [make_image(2)])
    assert st.run() == {"one": want1, "two": want2}
    st.leak_check()


def test_vectors_given_up_front_skip_the_encoder(model):
    prompt = image_prompt(1)
    im = make_image(1, with_pixels=False)
    im.vectors = vectors_for(1)
    st = Stack(model)
    req = st.add("r", prompt, [im])
    assert req.state == RequestState.WAITING and st.sched.has_work
    assert st.run() == {"r": reference(model, prompt, {image_key(1): vectors_for(1)})}
    assert st.vision.calls == []


def test_two_images_and_text_between_them(model):
    k1, k2 = image_key(1), image_key(2)
    prompt = ([1, 2] + [40, *vids.virtual_ids(k1, PER_TILE)] + [7, 8, 9]
              + [41, *vids.virtual_ids(k2, 2 * PER_TILE)] + [10, 11])
    want = reference(model, prompt, {k1: vectors_for(1, 1), k2: vectors_for(2, 2)})
    for chunk in (4, 512):
        st = Stack(model, max_prefill_tokens=chunk)
        st.add("r", prompt, [make_image(1, 1), make_image(2, 2)])
        assert st.run() == {"r": want}
        st.leak_check()


# ---------------------------------------------------------------------------
# chunked prefill and batching
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk", [1, 2, 3, 5, 7, 8, 16, 512])
@pytest.mark.parametrize("align", [True, False])
def test_chunked_prefill_gives_the_same_tokens(model, chunk, align):
    """A chunk boundary may fall anywhere, including inside a tile's vectors."""
    prompt = image_prompt(3, n_tiles=4)
    want = reference(model, prompt, {image_key(3): vectors_for(3, 4)})
    st = Stack(model, max_prefill_tokens=chunk, chunk_to_block_boundary=align)
    st.add("r", prompt, [make_image(3, 4)])
    assert st.run() == {"r": want}
    assert st.model.spliced_rows >= 0
    st.leak_check()


def test_every_image_row_is_spliced_exactly_once_under_chunking():
    prompt = image_prompt(3, n_tiles=4)
    st = Stack(TinyMMModel(), max_prefill_tokens=3, chunk_to_block_boundary=False)
    st.add("r", prompt, [make_image(3, 4)])
    st.run()
    assert st.model.spliced_rows == 4 * PER_TILE


def test_batched_with_text_and_other_images_equals_solo(model):
    prompts = {
        "img1": (image_prompt(1), [1]),
        "img2": (image_prompt(2, n_tiles=5, question=(20, 21)), [2]),
        "same1": (image_prompt(1, question=(30, 31, 32, 33)), [1]),
        "text": ([5, 6, 7, 8, 9, 10, 11], []),
    }
    n = {1: 3, 2: 5}
    solo = {rid: reference(model, ids, {image_key(s): vectors_for(s, n[s]) for s in seeds})
            for rid, (ids, seeds) in prompts.items()}
    for chunk in (4, 512):
        st = Stack(model, max_prefill_tokens=chunk, max_batch_size=3)
        for rid, (ids, seeds) in prompts.items():
            st.add(rid, ids, [make_image(s, n[s]) for s in seeds] or None)
        assert st.run() == solo
        st.leak_check()


# ---------------------------------------------------------------------------
# test 9, through the scheduler
# ---------------------------------------------------------------------------


def test_unresolved_virtual_id_raises_before_any_forward_pass():
    st = Stack(TinyMMModel())
    # A prompt with image positions, submitted as if it were text.
    st.add("bad", image_prompt(1))
    with pytest.raises(ValueError, match="virtual id"):
        st.sched.step()
    assert st.model.forwards == 0

    st = Stack(TinyMMModel())
    req = st.add("bad", image_prompt(1), [make_image(1)])
    st.sched.step()                                   # encodes
    req.image_vectors = {}                            # lose the vectors
    with pytest.raises(ValueError, match="no vectors for image"):
        st.sched.step()
    assert st.model.forwards == 0


def test_malformed_and_unsupported_image_requests_are_refused():
    st = Stack(TinyMMModel())
    with pytest.raises(ValueError, match="not in Request.images"):
        st.sched.add_request(Request("x", image_prompt(1), images=[make_image(2)]))
    with pytest.raises(ValueError, match="has 5"):
        st.sched.add_request(Request("y", image_prompt(1, n_tiles=3), images=[make_image(1, 1)]))
    with pytest.raises(ValueError, match="once"):
        st.sched.add_request(Request("z", image_prompt(1), images=[make_image(1), make_image(1)]))

    class NoImages:                                    # e.g. the tensor-parallel executor
        model = backend = None

    sched = Scheduler(None, None, st.alloc, SchedulerConfig(), executor=NoImages())
    with pytest.raises(ValueError, match="cannot serve image requests"):
        sched.add_request(Request("t", image_prompt(1), images=[make_image(1)]))


# ---------------------------------------------------------------------------
# test 11: recompute preemption in the middle of an image, and during decode
# ---------------------------------------------------------------------------


def _run_with_forced_preemption(model, when: str, policy=PreemptionPolicy.RECOMPUTE,
                                prefix_cache=False):
    prompt = image_prompt(4, n_tiles=4)
    st = Stack(model, max_prefill_tokens=3, chunk_to_block_boundary=False,
               preemption_policy=policy, prefix_cache=prefix_cache)
    req = st.add("r", prompt, [make_image(4, 4)])
    other = st.add("other", [9, 8, 7, 6, 5])
    first_image = next(i for i, t in enumerate(prompt) if t < 0)
    fired = 0
    for _ in range(2000):
        if not st.sched.has_work:
            break
        st.sched.step()
        if fired:
            continue
        if when == "prefill" and req.state == RequestState.PREFILL \
                and first_image + PER_TILE + 2 < req.prefill_pos < len(prompt) - 8:
            # Mid-prompt, past at least one whole tile, with image positions
            # both behind and ahead of the cut.
            assert any(t < 0 for t in prompt[req.prefill_pos:])
            st.sched._preempt(req)
            fired += 1
        elif when == "decode" and len(req.output_ids) == 5:
            st.sched._preempt(req)
            fired += 1
    assert fired == 1 and st.sched.preemption.total == 1
    out = {r.request_id: list(r.output_ids) for r in st.sched.finished}
    assert set(out) == {"r", "other"} and other.state == RequestState.FINISHED
    st.leak_check()
    return prompt, out["r"], req


@pytest.mark.parametrize("when", ["prefill", "decode"])
@pytest.mark.parametrize("prefix_cache", [False, True])
def test_recompute_preemption_keeps_the_output(model, when, prefix_cache):
    prompt, got, req = _run_with_forced_preemption(model, when, prefix_cache=prefix_cache)
    assert got == reference(model, prompt, {image_key(4): vectors_for(4, 4)})
    assert req.preemption_count == 1
    if when == "decode":
        # The resumed prefill walked prompt + generated tokens, image included.
        assert req.resume_tokens[:len(prompt)] == prompt
    assert req.mm.tiles_encoded == 4, "preemption must not re-run the encoder"


@pytest.mark.parametrize("when", ["prefill", "decode"])
def test_swap_preemption_keeps_the_output(model, when):
    prompt, got, _ = _run_with_forced_preemption(model, when, policy=PreemptionPolicy.SWAP)
    assert got == reference(model, prompt, {image_key(4): vectors_for(4, 4)})


def test_real_memory_pressure_preempts_image_requests_and_keeps_every_output(model):
    seeds = [1, 2, 3, 4]
    prompts = {f"r{s}": image_prompt(s, n_tiles=2, question=(10 + s, 11)) for s in seeds}
    want = {f"r{s}": reference(model, prompts[f"r{s}"], {image_key(s): vectors_for(s, 2)}, 20)
            for s in seeds}
    tight = 22                                        # blocks of 4 tokens

    off = Stack(model, num_blocks=tight, enable_preemption=False, max_prefill_tokens=8)
    for s in seeds:
        off.add(f"r{s}", prompts[f"r{s}"], [make_image(s, 2)], max_tokens=20)
    with pytest.raises(AllocationError):
        off.run()                                     # the rig really runs out

    st = Stack(model, num_blocks=tight, max_prefill_tokens=8)
    for s in seeds:
        st.add(f"r{s}", prompts[f"r{s}"], [make_image(s, 2)], max_tokens=20)
    assert st.run() == want
    assert st.sched.preemption.total > 0
    assert st.vision.tiles == 8, "each image is encoded once, however often it is preempted"
    st.leak_check()


# ---------------------------------------------------------------------------
# the prefix cache with virtual ids (CPU versions of tests 7 and 2)
# ---------------------------------------------------------------------------


def test_prefix_cache_never_serves_one_image_for_another(model):
    q = (10, 11, 12, 13, 14, 15, 16, 17)
    a, b = image_prompt(1, question=q), image_prompt(2, question=q)
    want_a = reference(model, a, {image_key(1): vectors_for(1)})
    want_b = reference(model, b, {image_key(2): vectors_for(2)})
    assert want_a != want_b

    st = Stack(model, prefix_cache=True)
    st.add("a", a, [make_image(1)])
    assert st.run() == {"a": want_a}
    rb = st.add("b", b, [make_image(2)])
    assert st.run()["b"] == want_b
    # Only the text block in front of the image may be shared.
    assert rb.prefix_cached_tokens == 0 or rb.prefix_cached_tokens <= 4
    st.leak_check()


def test_prefix_cache_reuses_the_same_image_and_the_output_is_unchanged(model):
    a = image_prompt(1, question=(10, 11, 12))
    b = image_prompt(1, question=(20, 21, 22, 23))
    want_b = reference(model, b, {image_key(1): vectors_for(1)})
    st = Stack(model, prefix_cache=True)
    st.add("a", a, [make_image(1)])
    st.run()
    forwards = st.model.spliced_rows
    rb = st.add("b", b, [make_image(1)])
    assert st.run()["b"] == want_b
    last_image = max(i for i, t in enumerate(b) if t < 0)
    assert rb.prefix_cached_tokens >= (last_image // BLOCK) * BLOCK > 0
    # The reused positions were not spliced again: their KV came from the cache.
    assert st.model.spliced_rows - forwards < 3 * PER_TILE
    st.leak_check()


def test_cache_insert_keys_are_the_virtual_ids(model):
    prompt = image_prompt(1)
    st = Stack(model, prefix_cache=True)
    st.add("a", prompt, [make_image(1)], max_tokens=4)
    st.run()
    assert st.prefix.match(prompt + [0] * BLOCK).n_tokens >= (len(prompt) // BLOCK) * BLOCK
    placeholder = [IMAGE_TOKEN if t < 0 else t for t in prompt]
    assert st.prefix.match(placeholder + [0] * BLOCK).n_tokens <= 4
    assert VOCAB > IMAGE_TOKEN and DTYPE == torch.float64


# ---------------------------------------------------------------------------
# session retention: history keys hold virtual ids
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("policy", ["pin", "offload"])
def test_session_retention_with_an_image_in_the_history(model, policy):
    from serving.cache.radix import RadixCache
    from serving.scheduler.retention import Retention, RetentionConfig

    turn1 = image_prompt(5)
    vec = {image_key(5): vectors_for(5)}
    out1 = reference(model, turn1, vec, 6)
    turn2 = turn1 + out1 + [20, 21, 22]
    out2 = reference(model, turn2, vec, 6)

    st = Stack(model)
    st.prefix = RadixCache(st.alloc, block_copy=st.backend.copy_block)
    sched = Scheduler(model, st.backend, st.alloc, SchedulerConfig(), prefix_cache=st.prefix,
                      retention=RetentionConfig(policy=Retention(policy)),
                      image_cache=st.image_cache)
    sched.executor.vision, sched.executor.image_token_id = st.vision, IMAGE_TOKEN
    st.sched = sched

    st.add("t1", turn1, [make_image(5)], max_tokens=6, session_id="s", session_returns=True)
    assert st.run()["t1"] == out1
    kept = sched.retention.sessions["s"]
    assert any(t < 0 for t in kept.history), "the history key must hold the virtual ids"
    r2 = st.add("t2", turn2, [make_image(5)], max_tokens=6, session_id="s")
    assert st.run()["t2"] == out2
    assert r2.prefix_cached_tokens >= (len(turn1) // BLOCK) * BLOCK
    st.leak_check()


def test_paged_session_splices_image_vectors(model):
    """The single-sequence loop gate G2 uses gives the scheduler's answer."""
    from serving.engine_iface.runner import greedy_device, paged_generate

    prompt = image_prompt(1)
    vec = {image_key(1): vectors_for(1)}
    st = Stack(model)
    st.model.image_token_id = None
    gen = paged_generate(model, st.backend, st.alloc, prompt, greedy_device,
                         max_tokens=MAX_TOKENS, stop_ids=(), image_vectors=vec)
    with pytest.raises(ValueError, match="no image placeholder"):
        next(gen)

    class Profiled:                      # give the session the placeholder id
        image_token_id = IMAGE_TOKEN

    model.profile = Profiled()
    try:
        got = list(paged_generate(model, st.backend, st.alloc, prompt, greedy_device,
                                  max_tokens=MAX_TOKENS, stop_ids=(), image_vectors=vec))
        assert got == reference(model, prompt, vec)
        with pytest.raises(ValueError, match="virtual id"):
            list(paged_generate(model, st.backend, st.alloc, prompt, greedy_device,
                                max_tokens=2, stop_ids=()))
    finally:
        del model.profile
    assert st.alloc.num_used == 0
