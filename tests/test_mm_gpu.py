"""
Image cache and prefix cache on the REAL SmolVLM2 weights (milestone M5).

The CPU suite (tests/test_mm_cache.py, tests/test_mm_scheduler.py) proves the
bookkeeping with a fake model: which vectors land on which rows, which blocks
are reused, what is pinned and what is evicted. What it cannot prove is that
the real encoder, the real fp16 attention kernel and real cached KV give the
same tokens. These are the plan's correctness tests 7, 8, 10 and 12 on real
weights.

WHAT COUNTS AS A FAILURE
------------------------
Exact token equality between a run with caches on and a clean run with every
cache off. The caches change which request computed a tensor, never the
arithmetic, so there is no tolerance to appeal to.

One thing is held fixed to make that demand fair: every image here has five
tiles and the encoder is capped at five tiles per step, so each image is always
encoded in a call of its own. fp16 kernels may round differently when the same
tile sits in a differently sized batch; that is a property of the encoder
kernels, not of the caches, and `test_encoder_batch_composition` measures it
separately.

Inputs are synthetic tiles (random pixel tensors with a fixed seed) and real
tokenizer ids. The point is provenance, not picture content.

    REQUIRE_GPU=1 SMOLVLM_WEIGHTS_PATH=/path/to/SmolVLM2-2.2B-Instruct \\
        pytest tests/test_mm_gpu.py -v -s
"""

import os
import random
from pathlib import Path

import pytest
import torch

from serving.cache.radix import RadixCache
from serving.memory.allocator import BlockAllocator
from serving.multimodal import prompt as P
from serving.multimodal.image_cache import ImageCache
from serving.multimodal.tiles import tile_grid
from serving.scheduler.encode_stage import ImageStatus, RequestImage
from serving.scheduler.scheduler import Request, Scheduler, SchedulerConfig


def _cuda_status() -> str | None:
    if not torch.cuda.is_available():
        return "torch.cuda.is_available() is False"
    cap = torch.cuda.get_device_capability(0)
    if cap < (8, 0):
        return f"{torch.cuda.get_device_name(0)} is sm_{cap[0]}{cap[1]}; needs sm_80+"
    return None


WEIGHTS_PATH = os.environ.get("SMOLVLM_WEIGHTS_PATH", "")


def _weights_status() -> str | None:
    if not WEIGHTS_PATH:
        return "SMOLVLM_WEIGHTS_PATH is not set"
    if not (Path(WEIGHTS_PATH) / "config.json").exists():
        return f"no config.json in SMOLVLM_WEIGHTS_PATH={WEIGHTS_PATH}"
    return None


_REASON = _cuda_status() or _weights_status()

# Same discipline as tests/test_radix_gpu.py: a skipped gate and a passing gate
# look the same in a job log, so REQUIRE_GPU=1 turns "cannot run" into a hard
# collection failure.
if _REASON and os.environ.get("REQUIRE_GPU") == "1":
    pytest.fail(
        f"REQUIRE_GPU=1 but the image-cache GPU tests cannot run: {_REASON}. "
        "A skipped gate must not be reported as a pass.",
        pytrace=False,
    )

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(_REASON is not None, reason=_REASON or ""),
]

BLOCK_SIZE = 16
NUM_BLOCKS = 4096
DEVICE = "cuda:0"
GRID = tile_grid(480, 640, longest_edge=768)         # 2 x 2 tiles + the global tile
N_TILES = GRID.n_tiles                                # 5
LONG = -1                                             # question index of LONG_QUESTION
QUESTIONS = [
    "Can you describe this image?", "What is the main object in this picture?",
    "What colours do you see?", "Is this indoors or outdoors?", "How many people are there?",
]
# For the lazy-mode test. The prefix cache shares whole blocks of 16 tokens, so
# cached KV "covers" an image only if a block boundary falls after the image's
# last position inside the shared part of the prompt. A question this long puts
# more than 16 shared tokens after the image, which guarantees one.
LONG_QUESTION = ("Please look at this picture carefully and tell me, in one short and simple "
                 "sentence, what the most important thing in it is and where it is.")


@pytest.fixture(scope="module")
def real():
    from transformers import AutoTokenizer

    from serving.model.llama import LlamaServing
    from serving.model.loader import load_config, load_llama_weights, load_vision_weights
    from serving.model.profile import profile_of
    from serving.model.vision import VisionEncoder
    from serving.server.app import HFChatTokenizer

    cfg = load_config(WEIGHTS_PATH)
    profile = profile_of(cfg)
    assert profile.is_multimodal, f"{WEIGHTS_PATH} is not a multimodal checkpoint"
    model = LlamaServing(
        load_llama_weights(WEIGHTS_PATH, cfg, device=DEVICE, dtype=torch.float16),
        cfg, device=DEVICE)
    vision = VisionEncoder(
        load_vision_weights(WEIGHTS_PATH, device=DEVICE, dtype=torch.float16, profile=profile),
        out_dtype=torch.float16)
    tok = HFChatTokenizer(AutoTokenizer.from_pretrained(WEIGHTS_PATH), profile=profile)
    assert GRID.n_tiles == 5 and vision.tokens_per_tile == 81
    return model, cfg, vision, tok


def image_key(seed: int) -> int:
    return (0x9E3779B97F4A7C15F39CC0605CEDC834 * (seed + 1)) % (1 << 128)


def pixels(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(4000 + seed)
    return (torch.rand(N_TILES, 3, 384, 384, generator=g) * 2 - 1)


def make_image(seed: int, with_pixels: bool = True) -> RequestImage:
    return RequestImage(key=image_key(seed), n_tiles=N_TILES,
                        pixel_values=pixels(seed) if with_pixels else None)


def prompt(tok, seed: int, q: int) -> list[int]:
    question = LONG_QUESTION if q == LONG else QUESTIONS[q]
    return P.build_chat_virtual_ids(
        [("user", [P.ImagePart(0), question])], [(GRID, image_key(seed))], tok.encode_text)


class Stack:
    def __init__(self, real, *, prefix_cache=False, image_cache_bytes=0, num_blocks=NUM_BLOCKS,
                 **cfg):
        from serving.backends.paged_torch import PagedTorchBackend

        model, config, vision, self.tok = real
        self.alloc = BlockAllocator(num_blocks=num_blocks, block_size=BLOCK_SIZE)
        self.backend = PagedTorchBackend(
            num_layers=config["num_hidden_layers"], num_blocks=num_blocks,
            block_size=BLOCK_SIZE, n_kv_heads=config["num_key_value_heads"],
            n_heads=config["num_attention_heads"], head_dim=config["head_dim"],
            device=model.device, dtype=torch.float16)
        self.prefix = RadixCache(self.alloc, block_copy=self.backend.copy_block) \
            if prefix_cache else None
        self.image_cache = ImageCache(image_cache_bytes)
        cfg.setdefault("max_encode_tiles_per_step", N_TILES)   # one image per encoder call
        cfg.setdefault("stop_ids", frozenset(model.stop_ids))
        self.sched = Scheduler(model, self.backend, self.alloc, SchedulerConfig(**cfg),
                               prefix_cache=self.prefix, image_cache=self.image_cache)
        self.sched.executor.vision = vision
        self.encoded_tiles = lambda: self.sched.encode_stage.snapshot()["tiles_encoded_total"]

    def add(self, rid, seed, q, max_tokens=16, with_pixels=True, **kw) -> Request:
        req = Request(request_id=rid, prompt_ids=prompt(self.tok, seed, q),
                      max_tokens=max_tokens, ignore_eos=True,
                      images=[make_image(seed, with_pixels)], **kw)
        assert self.sched.add_request(req)
        return req

    def run(self) -> dict[str, list[int]]:
        self.sched.run_until_idle()
        return {r.request_id: list(r.output_ids) for r in self.sched.finished}

    def leak_check(self):
        if self.prefix is not None:
            self.prefix.clear()
        assert self.alloc.num_used == 0
        self.image_cache.check_invariants()
        assert self.image_cache.bytes_pinned == 0 and not self.sched.encoding


def solo(real, seed, q, max_tokens=16) -> list[int]:
    """The clean answer: alone, both caches off, whole-prompt prefill."""
    st = Stack(real, max_prefill_tokens=8192)
    st.add("ref", seed, q, max_tokens)
    out = st.run()["ref"]
    st.leak_check()
    return out


ENTRY_BYTES = N_TILES * 81 * 2048 * 2                 # one image's vectors in fp16


def test_image_changes_the_answer(real):
    """Control: if two different images gave the same tokens, every equality
    below would pass with the image path disconnected."""
    assert solo(real, 1, 0) != solo(real, 2, 0)


@pytest.mark.parametrize("prefix_cache", [False, True])
@pytest.mark.parametrize("image_cache", [0, 16 * ENTRY_BYTES])
def test_caches_on_and_off_give_the_same_tokens(real, prefix_cache, image_cache):
    """Plan test 7."""
    work = [("a1", 1, 0), ("b", 2, 0), ("a2", 1, 1)]
    want = {rid: solo(real, s, q) for rid, s, q in work}
    st = Stack(real, prefix_cache=prefix_cache, image_cache_bytes=image_cache)
    reqs = {}
    for rid, s, q in work:
        reqs[rid] = st.add(rid, s, q)
        st.run()
    got = {r.request_id: list(r.output_ids) for r in st.sched.finished}
    assert got == want, "a cache changed the output"
    if image_cache:
        assert st.encoded_tiles() == 2 * N_TILES, "the repeated image was encoded again"
    if prefix_cache:
        # The same image reuses its KV; a different image shares only the text in front.
        assert reqs["a2"].prefix_cached_tokens >= 400
        assert reqs["b"].prefix_cached_tokens < BLOCK_SIZE * 2
    st.leak_check()


def test_200_random_requests_match_the_all_caches_off_run(real):
    """Plan test 8: 10 images, 5 questions, ragged arrivals, every cache on."""
    rng = random.Random(8)
    work = [(f"r{i}", rng.randrange(10), rng.randrange(5)) for i in range(200)]
    clean = {}
    for _, s, q in work:
        if (s, q) not in clean:
            clean[(s, q)] = solo(real, s, q, max_tokens=8)

    budget = 4 * ENTRY_BYTES                          # room for 4 of the 10 images
    st = Stack(real, prefix_cache=True, image_cache_bytes=budget, max_batch_size=8,
               max_prefill_tokens=256)
    pending = list(work)
    while pending or st.sched.has_work:
        for _ in range(rng.randrange(0, 3)):
            if pending:
                rid, s, q = pending.pop(0)
                st.add(rid, s, q, max_tokens=8, with_pixels=rng.random() < 0.5,
                       on_need_pixels=lambda req, im, s=s: st.sched.provide_pixels(
                           req.request_id, im.key, pixels(s)))
        st.sched.step()
        assert st.image_cache.bytes_used <= budget
    got = {r.request_id: list(r.output_ids) for r in st.sched.finished}
    wrong = [(rid, s, q) for rid, s, q in work if got.get(rid) != clean[(s, q)]]
    assert not wrong, f"{len(wrong)} of 200 differ from the clean run, first: {wrong[:5]}"
    stats = st.image_cache.stats()
    print(f"\n200 requests: tiles encoded {st.encoded_tiles()} of {200 * N_TILES} without "
          f"caches; image cache hits {stats.hits} misses {stats.misses} "
          f"evictions {stats.evictions}")
    assert stats.hits > 0 and stats.evictions > 0
    st.leak_check()


def test_budget_eviction_and_reencode_gives_identical_vectors(real):
    """Plan test 10."""
    st = Stack(real, image_cache_bytes=2 * ENTRY_BYTES)
    first = {}
    for seed in (1, 2, 3):
        st.add(f"r{seed}", seed, 0, max_tokens=4)
        while st.sched.has_work:
            st.sched.step()
            assert st.image_cache.bytes_used <= 2 * ENTRY_BYTES
            key = image_key(seed)
            if key in st.image_cache:
                if st.sched.running:
                    assert st.image_cache.is_pinned(key)
                    assert not st.image_cache.evict(key), "a pinned entry was evicted"
                first[seed] = st.image_cache.peek(key).clone()
    stats = st.image_cache.stats()
    assert (stats.entries, stats.evictions) == (2, 1)
    assert image_key(1) not in st.image_cache
    before = list(st.sched.finished[0].output_ids)

    st.add("again", 1, 0, max_tokens=4)
    st.run()
    assert st.encoded_tiles() == 4 * N_TILES, "the evicted image was not re-encoded"
    assert torch.equal(st.image_cache.peek(image_key(1)), first[1]), \
        "re-encoding the same pixels gave different vectors"
    assert list(st.sched.finished[-1].output_ids) == before
    st.leak_check()


@pytest.mark.parametrize("has_pixels", [True, False])
def test_lazy_skip_then_kv_evicted_reencodes_and_answers_correctly(real, has_pixels):
    """Plan test 12. The repeat is the same prompt, so the shared part runs to
    the end of it (see LONG_QUESTION for why that matters)."""
    want = solo(real, 1, LONG)
    st = Stack(real, prefix_cache=True, lazy_image_encode=True)
    assert len(st.tok.encode_text(LONG_QUESTION)) >= 2 * BLOCK_SIZE
    st.add("warm", 1, LONG)
    st.run()
    tiles = st.encoded_tiles()

    # Lazy skip that holds: cached KV covers the image, nothing is encoded.
    b = st.add("b", 1, LONG, with_pixels=False,
               on_need_pixels=lambda req, im: pytest.fail("asked for pixels on a lazy skip"))
    assert b.images[0].status is ImageStatus.LAZY
    assert st.run()["b"] == want
    assert st.encoded_tiles() == tiles

    # Lazy skip whose KV is evicted before admission: back through the encode queue.
    asked = []

    def need(req, im):
        asked.append(req.request_id)
        st.sched.provide_pixels(req.request_id, im.key, pixels(1))

    c = st.add("c", 1, LONG, with_pixels=has_pixels, on_need_pixels=need)
    assert c.images[0].status is ImageStatus.LAZY
    st.prefix.clear()
    assert st.run()["c"] == want
    assert st.encoded_tiles() == tiles + N_TILES
    assert asked == ([] if has_pixels else ["c"])
    assert st.sched.encode_stage.snapshot()["lazy_requeues_total"] == 1
    st.leak_check()


def test_forced_preemption_recomputes_the_image_prefix(real):
    """Plan test 11 on real weights: preempted mid-decode, recomputed from the
    pinned vectors, same tokens."""
    want = {f"r{s}": solo(real, s, 0, max_tokens=48) for s in (1, 2)}
    st = Stack(real, image_cache_bytes=16 * ENTRY_BYTES, max_prefill_tokens=64)
    r1 = st.add("r1", 1, 0, max_tokens=48)
    st.add("r2", 2, 0, max_tokens=48)
    while len(r1.output_ids) < 10:
        st.sched.step()
    st.sched._preempt(r1)
    assert st.run() == want
    assert st.sched.preemption.total == 1
    st.leak_check()


def test_encoder_batch_composition(real):
    """
    Not a cache test: a measurement the cache tests rely on. The same tiles
    encoded alone and inside a larger batch must give vectors that agree to
    fp16 rounding (cosine above 0.9999 per vector). Whether they are bitwise
    equal is printed, because that decides whether an image-cache hit can ever
    differ from a fresh encode in the last bit.
    """
    _, _, vision, _ = real
    a, b = pixels(1).to(DEVICE), pixels(2).to(DEVICE)
    with torch.inference_mode():
        alone = vision.encode(a)
        again = vision.encode(a)
        batched = vision.encode(torch.cat([b, a]))[N_TILES:]
    assert torch.equal(alone, again), "the encoder is not deterministic for a fixed batch"
    cos = torch.nn.functional.cosine_similarity(
        alone.float().flatten(0, 1), batched.float().flatten(0, 1), dim=-1)
    print(f"\nencoder alone vs in a batch of {2 * N_TILES}: bitwise equal "
          f"{torch.equal(alone, batched)}, min cosine {cos.min().item():.6f}, "
          f"max abs diff {(alone.float() - batched.float()).abs().max().item():.5f}")
    assert cos.min().item() > 0.9999
