"""
Image cache and prefix cache on the REAL SmolVLM2 weights (milestone M5).

The CPU suite (tests/test_mm_cache.py, tests/test_mm_scheduler.py) proves the
bookkeeping with a fake model: which vectors land on which rows, which blocks
are reused, what is pinned and what is evicted. What it cannot prove is that
the real encoder, the real fp16 attention kernel and real cached KV give the
same tokens. These are the plan's correctness tests 7, 8, 10 and 12 on real
weights.

WHAT COUNTS AS A FAILURE (docs/vlm/FINDINGS.md V-021, V-022)
------------------------------------------------------------
Every test compares a run with caches, batching or preemption against the
"clean" answer: the same request alone, every cache off, the prompt prefilled
in one piece (`solo`). The caches change which request computed a tensor, never
the arithmetic. But gate G3 showed that fp16 output is not invariant to the
SHAPE of the computation: a different prefill chunk, a prefix served from
cached KV, or other requests in the batch move the last bit of a logit, and at
a position where the top two logits are nearly equal the argmax flips. So each
comparison is one of two kinds, and says which:

  strict     the run has the clean run's shapes (one request at a time, whole
             prompt in one prefill, no cached KV in front). Identical tokens
             are demanded. `same_tokens`.
  near-tie   the shapes differ by design (prefix-cache reuse, chunked prefill,
             batching, recompute). Tokens must be identical, OR the first
             differing position must be a MEASURED near-tie: the clean
             computation is repeated in-process, the clean tokens are fed up to
             that position, and there the top two logits must differ by less
             than 0.05 with the two runs' tokens being exactly those two. This
             is gate G3's rule and G3's code (`g3_gate.judge_mismatch`).
             `same_or_near_tie`.

A wrong vector, a wrong block or a stale cache entry changes logits by far
more than a rounding step and at positions that are not ties, so it fails
either kind.

One thing is held fixed throughout: every image has five tiles and the encoder
is capped at five tiles per step, so each image is always encoded in a call of
its own. `test_encoder_batch_composition` measures what batching the encoder
would change.

THE IMAGES
----------
Synthetic, but pictures: ten scenes that differ in colour and in shape (a red
disc on white, blue and yellow stripes, ...), cut into tiles the way the
processor cuts a 2 x 2 image. They were random noise at first, and the model
described two different noise images with the same words (" The image is a
completely black ..."), which made the control fail and, worse, would have let
a cache that mixed two images up pass every equality below.
`test_image_changes_the_answer` now proves the images are told apart.

GPU MEMORY
----------
A KV pool is 3.1 MiB per block for this model (24 layers, K and V). Each
`Stack` asks for the blocks its test needs and frees its pools in `close()`;
a fixture closes whatever a failed test left open. The first run built every
stack with 4,096 blocks (12.3 GiB) and never freed one.

    REQUIRE_GPU=1 SMOLVLM_WEIGHTS_PATH=/path/to/SmolVLM2-2.2B-Instruct \\
        pytest tests/test_mm_gpu.py -v -s
"""

import functools
import gc
import importlib.util
import os
import random
import traceback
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

def _load_g3():
    """Gate G3's rule and margin measurement: one implementation for both."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "vlm" / "g3_gate.py"
    spec = importlib.util.spec_from_file_location("g3_gate", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


g3 = _load_g3()

BLOCK_SIZE = 16
# Pool sizes, in blocks of 16 tokens. A request here is at most about 520
# positions (418 for the image, the question, 48 new tokens): 33 blocks.
SOLO_BLOCKS = 128               # one request                          0.4 GiB
NUM_BLOCKS = 256                # a few requests plus their cached KV  0.8 GiB
WIDE_BLOCKS = 2048              # 8 running + 50 cached prompts        6.1 GiB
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
                 "sentence, what the most important thing in it is and where it is. "
                 "Mention its colour and its shape as well, and do not add anything else.")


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


# (background RGB, foreground RGB, shape). Ten scenes; neighbours differ in
# colour AND shape so that a describing question has different answers.
SCENES = [
    ((0.05, 0.05, 0.05), (0.95, 0.95, 0.95), "checker"),
    ((1.00, 1.00, 1.00), (0.85, 0.05, 0.05), "disc"),
    ((0.95, 0.85, 0.10), (0.05, 0.15, 0.80), "vstripes"),
    ((0.05, 0.50, 0.10), (1.00, 1.00, 1.00), "square"),
    ((0.05, 0.05, 0.05), (0.95, 0.50, 0.05), "hstripes"),
    ((0.10, 0.20, 0.70), (0.95, 0.90, 0.10), "disc"),
    ((0.85, 0.05, 0.05), (0.05, 0.05, 0.05), "halves"),
    ((0.55, 0.10, 0.60), (0.10, 0.85, 0.85), "checker"),
    ((1.00, 1.00, 1.00), (0.05, 0.05, 0.05), "square"),
    ((0.50, 0.50, 0.50), (0.50, 0.50, 0.50), "plain"),
]
N_IMAGES = len(SCENES)


@functools.cache
def pixels(seed: int) -> torch.Tensor:
    """
    Scene `seed` as the processor would hand it over: `(5, 3, 384, 384)` fp32 in
    [-1, 1], the four quadrants of a 768 x 768 picture in reading order and then
    the whole picture at half size (the global tile, last). Read-only: callers
    share the tensor.
    """
    bg, fg, shape = SCENES[seed]
    side = 768
    axis = (torch.arange(side, dtype=torch.float32) + 0.5) / side
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    if shape == "disc":
        mask = (xx - 0.5) ** 2 + (yy - 0.5) ** 2 < 0.33 ** 2
    elif shape == "square":
        mask = ((xx - 0.5).abs() < 0.3) & ((yy - 0.5).abs() < 0.3)
    elif shape == "vstripes":
        mask = (xx * 8).floor() % 2 == 0
    elif shape == "hstripes":
        mask = (yy * 8).floor() % 2 == 0
    elif shape == "checker":
        mask = ((xx * 4).floor() + (yy * 4).floor()) % 2 == 0
    elif shape == "halves":
        mask = xx < 0.5
    else:
        mask = torch.zeros_like(xx, dtype=torch.bool)
    canvas = torch.where(mask, torch.tensor(fg).view(3, 1, 1), torch.tensor(bg).view(3, 1, 1))
    g = torch.Generator().manual_seed(4000 + seed)
    canvas = (canvas + 0.04 * (torch.rand(3, side, side, generator=g) - 0.5)).clamp(0, 1)
    half = side // 2
    tiles = [canvas[:, r:r + half, c:c + half] for r in (0, half) for c in (0, half)]
    tiles.append(torch.nn.functional.avg_pool2d(canvas[None], 2)[0])
    out = (torch.stack(tiles) * 2 - 1).contiguous()
    assert out.shape == (N_TILES, 3, 384, 384)
    return out


def make_image(seed: int, with_pixels: bool = True) -> RequestImage:
    return RequestImage(key=image_key(seed), n_tiles=N_TILES,
                        pixel_values=pixels(seed) if with_pixels else None)


def prompt(tok, seed: int, q: int) -> list[int]:
    question = LONG_QUESTION if q == LONG else QUESTIONS[q]
    return P.build_chat_virtual_ids(
        [("user", [P.ImagePart(0), question])], [(GRID, image_key(seed))], tok.encode_text)


_LIVE: list["Stack"] = []          # stacks not yet closed; see `_release_stacks`
GIB = 1024 ** 3


def _free_gpu_bytes() -> int:
    """Bytes a new tensor could get: free on the device plus PyTorch's own cache."""
    free, _ = torch.cuda.mem_get_info()
    return int(free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated())


def _reclaim() -> None:
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture(autouse=True)
def _release_stacks():
    """
    Whatever a test built is freed before the next test starts, pass or fail.
    A failed test's traceback keeps its frames (and their `Stack`) alive until
    the session ends; `close()` empties the pools themselves, so that does not
    matter.
    """
    yield
    left = len(_LIVE)
    for st in list(_LIVE):
        st.close()
    _reclaim()
    print(f"\n[gpu memory after test: {torch.cuda.memory_allocated() / GIB:.2f} GiB allocated, "
          f"{_free_gpu_bytes() / GIB:.1f} GiB obtainable"
          + (f"; closed {left} stack(s) the test left open" if left else "") + "]")


class Stack:
    """A scheduler with its own KV pool. Use as a context manager, or `close()`."""

    def __init__(self, real, *, prefix_cache=False, image_cache_bytes=0, num_blocks=NUM_BLOCKS,
                 **cfg):
        from serving.backends.paged_torch import PagedTorchBackend

        model, config, vision, self.tok = real
        self.closed = False
        need = PagedTorchBackend.estimate_pool_bytes(
            num_layers=config["num_hidden_layers"], num_blocks=num_blocks,
            block_size=BLOCK_SIZE, n_kv_heads=config["num_key_value_heads"],
            head_dim=config["head_dim"], dtype=torch.float16)
        if _free_gpu_bytes() < need + GIB:
            _reclaim()
        have = _free_gpu_bytes()
        assert have >= need + GIB, (
            f"a {num_blocks}-block KV pool needs {need / GIB:.1f} GiB plus 1 GiB of working "
            f"room, {have / GIB:.1f} GiB is obtainable ({len(_LIVE)} stack(s) still open): "
            "an earlier stack was not closed, or the GPU is shared")
        self.alloc = BlockAllocator(num_blocks=num_blocks, block_size=BLOCK_SIZE)
        try:
            self.backend = PagedTorchBackend(
                num_layers=config["num_hidden_layers"], num_blocks=num_blocks,
                block_size=BLOCK_SIZE, n_kv_heads=config["num_key_value_heads"],
                n_heads=config["num_attention_heads"], head_dim=config["head_dim"],
                device=model.device, dtype=torch.float16)
        except BaseException as e:
            # A pool that died half built (out of memory) lives on in the
            # frames of the exception's traceback, which pytest keeps. Empty
            # those frames so the layers already allocated are returned.
            traceback.clear_frames(e.__traceback__)
            _reclaim()
            raise
        _LIVE.append(self)
        self.prefix = RadixCache(self.alloc, block_copy=self.backend.copy_block) \
            if prefix_cache else None
        self.image_cache = ImageCache(image_cache_bytes)
        cfg.setdefault("max_encode_tiles_per_step", N_TILES)   # one image per encoder call
        cfg.setdefault("stop_ids", frozenset(model.stop_ids))
        self.sched = Scheduler(model, self.backend, self.alloc, SchedulerConfig(**cfg),
                               prefix_cache=self.prefix, image_cache=self.image_cache)
        self.sched.executor.vision = vision
        self.encoded_tiles = lambda: self.sched.encode_stage.snapshot()["tiles_encoded_total"]

    def __enter__(self) -> "Stack":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        """
        Return the pools to the GPU now. Idempotent. The pool tensors are
        dropped from the backend itself, so the memory comes back even while
        something (a traceback, a reference cycle the collector has not reached)
        still holds the stack, the scheduler or a request.
        """
        if self.closed:
            return
        self.closed = True
        if self in _LIVE:
            _LIVE.remove(self)
        sched = self.sched
        for req in [*sched.running, *sched.waiting, *sched.encoding, *sched.finished]:
            req.image_vectors = None
            for im in req.images or ():
                im.vectors = im.pixel_values = None
        for queue in (sched.running, sched.waiting, sched.encoding, sched.finished):
            queue.clear()
        sched.encode_stage.jobs.clear()
        sched.executor.vision = None            # the shared encoder is not ours to free
        self.backend.k_pool.clear()
        self.backend.v_pool.clear()
        sched.image_cache = self.image_cache = ImageCache(0)    # drops the cached vectors
        self.prefix = None
        _reclaim()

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
    with Stack(real, num_blocks=SOLO_BLOCKS, max_prefill_tokens=8192) as st:
        st.add("ref", seed, q, max_tokens)
        out = st.run()["ref"]
        st.leak_check()
    return out


ENTRY_BYTES = N_TILES * 81 * 2048 * 2                 # one image's vectors in fp16


# --------------------------------------------------------------------------- #
# comparing a run with the clean answer
# --------------------------------------------------------------------------- #

def judge_difference(real, seed: int, q: int, want: list[int], got: list[int]) -> dict:
    """
    Gate G3's judgement of the first position where `got` leaves `want`: the
    clean computation again (the prompt prefilled whole through `PagedSession`,
    `want` fed up to that position) and the top-2 margin of its logits there.
    """
    from serving.engine_iface.runner import PagedSession

    model, _, vision, tok = real
    row = {"request": f"image {seed} question {q}", "missing": False, "want": list(want),
           "got": list(got), "first_divergence": g3.first_divergence(want, got)}
    if not g3.measurable(row):
        return g3.judge_mismatch(row, None)
    with Stack(real, num_blocks=SOLO_BLOCKS) as st, torch.inference_mode():
        encoded = vision.encode(pixels(seed))             # alone, as the scheduler encodes it
        vectors = {image_key(seed): encoded.reshape(-1, encoded.shape[-1])}
        session = PagedSession(st.alloc, model, st.backend)
        try:
            m = g3.measure_position(session, prompt(tok, seed, q), vectors,
                                    want[:row["first_divergence"]])
        finally:
            session.free()
    return {"position": row["first_divergence"], **g3.judge_mismatch(row, m)}


def _describe(real, seed, q, want, got) -> str:
    j = judge_difference(real, seed, q, want, got)
    keep = ("position", "baseline_token", "got_token", "margin", "top2_ids", "near_tie", "why")
    return (f"image {seed} question {q} differs from the clean run: "
            f"{ {k: j[k] for k in keep if k in j} }\n  clean {want}\n  got   {got}")


def same_tokens(real, seed, q, want, got) -> None:
    """Strict: the run has the clean run's shapes, so the tokens must be equal.
    On failure the message says whether the position is a near-tie, because
    that tells a rounding difference from a wrong tensor."""
    assert got == want, "identical tokens were demanded (same shapes as the clean run); " \
        + _describe(real, seed, q, want, got)


def same_or_near_tie(real, seed, q, want, got) -> bool:
    """Shapes differ by design: identical, or first differing at a measured
    near-tie. Returns True when the near-tie reading was needed."""
    if got == want:
        return False
    assert got is not None and len(got) == len(want), \
        f"image {seed} question {q}: got {got}, the clean run gave {want}"
    j = judge_difference(real, seed, q, want, got)
    assert j["near_tie"], _describe(real, seed, q, want, got)
    print(f"\n  near-tie accepted: image {seed} question {q} position {j['position']} "
          f"margin {j['margin']} tokens {j['top2_ids']}")
    return True


# --------------------------------------------------------------------------- #
# controls: the harness itself
# --------------------------------------------------------------------------- #

def test_stack_close_returns_its_gpu_memory(real):
    """FINDINGS V-022: nine tests died because stacks were never released."""
    solo(real, 1, 0, max_tokens=4)                   # anything the model builds on first use
    _reclaim()
    before = torch.cuda.memory_allocated()
    st = Stack(real, num_blocks=1024)
    pool = st.backend.pool_bytes()
    assert torch.cuda.memory_allocated() - before >= pool > 2 * GIB
    st.add("r", 1, 0, max_tokens=4)
    st.run()
    keep_alive = [st, st.sched, st.backend]          # references must not matter
    st.close()
    st.close()                                       # idempotent
    assert torch.cuda.memory_allocated() - before < 64 * 1024 * 1024, \
        "close() left most of the pool allocated"
    assert st not in _LIVE and keep_alive


def first_prefill(real, monkeypatch, seed: int, q: int) -> tuple[int, torch.Tensor, list[int]]:
    """
    A clean run of one request through the scheduler, watching the model's
    forward pass: how many embedding rows the first pass overwrote with image
    vectors, that pass's logits, and the tokens generated.
    """
    model = real[0]
    seen: list[tuple[int, torch.Tensor]] = []
    forward = model.forward_varlen

    def watching(tokens, meta, backend, embed_rows=None, embed_values=None):
        logits = forward(tokens, meta, backend, embed_rows=embed_rows, embed_values=embed_values)
        seen.append((0 if embed_rows is None else int(embed_rows.numel()),
                     logits[0].float().clone()))
        return logits

    with monkeypatch.context() as mp:
        mp.setattr(model, "forward_varlen", watching, raising=False)
        out = solo(real, seed, q)
    return seen[0][0], seen[0][1], out


def test_image_changes_the_answer(real, monkeypatch):
    """
    Control: if the image did not reach the model, or two different images gave
    the same tokens, every equality below would pass for the wrong reason.

    Three readings, from the hardest to argue with to the most useful:

      1. The first forward pass overwrites exactly one embedding row per image
         position (5 tiles x 81) with encoder output.
      2. Logits. The same request twice gives the same first-step logits (to
         within `repeat`); two different images move them by at least 0.1 and
         by at least 100 times `repeat`. Two pictures cannot honestly produce
         the same 49,280 logits, so this cannot fail on a working image path,
         and it cannot pass on a disconnected one.
      3. Tokens. The ten scenes get at least five different descriptions, and
         the two images the cache tests rely on (1 and 2) get different ones.
         A single pair can honestly share an answer (FINDINGS V-018: "how many
         people?" asked of two pictures with none), which is why this reading
         uses a describing question, pictures that differ in colour and shape,
         and ten of them.
    """
    tok = real[3]
    rows_a, logits_a, out_a = first_prefill(real, monkeypatch, 1, 0)
    rows_a2, logits_a2, out_a2 = first_prefill(real, monkeypatch, 1, 0)
    rows_b, logits_b, out_b = first_prefill(real, monkeypatch, 2, 0)
    assert rows_a == rows_a2 == rows_b == N_TILES * 81, \
        "the first prefill did not splice one vector per image position"

    repeat = (logits_a - logits_a2).abs().max().item()
    moved = (logits_a - logits_b).abs().max().item()
    print(f"\nfirst-step logits: same image twice differ by {repeat:.5f} at most, two images "
          f"by {moved:.3f}; top token {int(logits_a.argmax())} vs {int(logits_b.argmax())}")
    assert out_a == out_a2, "the clean run is not repeatable; no comparison below means anything"
    assert moved > max(0.1, 100 * repeat), \
        "a different image did not move the logits: the image path is disconnected"

    outs = {1: out_a, 2: out_b}
    for seed in range(N_IMAGES):
        if seed not in outs:
            outs[seed] = solo(real, seed, 0)
        print(f"  image {seed} {SCENES[seed][2]:>8}: {tok.decode(outs[seed])!r}")
    distinct = len({tuple(o) for o in outs.values()})
    assert distinct >= N_IMAGES // 2, \
        f"only {distinct} different descriptions for {N_IMAGES} different pictures"
    assert outs[1] != outs[2], "images 1 and 2 are described identically; the cache tests " \
        "below could not tell them apart"


# --------------------------------------------------------------------------- #
# plan tests 7, 8, 10, 12 and forced preemption
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("prefix_cache", [False, True])
@pytest.mark.parametrize("image_cache", [0, 16 * ENTRY_BYTES])
def test_caches_on_and_off_give_the_same_tokens(real, prefix_cache, image_cache):
    """
    Plan test 7. One request at a time and whole-prompt prefill, as in the
    clean run. Without the prefix cache that is the clean run's shape exactly
    (an image-cache hit hands back the vectors an encode of that image alone produced), so the
    comparison is strict. With it, a later request prefills only what follows
    its cached prefix, a different shape, so the near-tie reading applies.
    """
    work = [("a1", 1, 0), ("b", 2, 0), ("a2", 1, 1)]
    want = {rid: solo(real, s, q) for rid, s, q in work}
    assert want["a1"] != want["b"], "images 1 and 2 have the same clean answer: a cache " \
        "that mixed them up would pass"
    with Stack(real, prefix_cache=prefix_cache, image_cache_bytes=image_cache,
               max_prefill_tokens=8192) as st:
        reqs = {}
        for rid, s, q in work:
            reqs[rid] = st.add(rid, s, q)
            st.run()
        got = {r.request_id: list(r.output_ids) for r in st.sched.finished}
        assert set(got) == set(want)
        for rid, s, q in work:
            if prefix_cache and rid != "a1":         # a1 meets an empty prefix cache
                same_or_near_tie(real, s, q, want[rid], got[rid])
            else:
                same_tokens(real, s, q, want[rid], got[rid])
        if image_cache:
            assert st.encoded_tiles() == 2 * N_TILES, "the repeated image was encoded again"
        if prefix_cache:
            # The same image reuses its KV; a different image shares only the text in front.
            assert reqs["a2"].prefix_cached_tokens >= 400
            assert reqs["b"].prefix_cached_tokens < BLOCK_SIZE * 2
        assert st.sched.preemption.total == 0, "the pool was too small: a request was preempted"
        st.leak_check()


def test_200_random_requests_match_the_all_caches_off_run(real):
    """
    Plan test 8: 10 images, 5 questions, ragged arrivals, every cache on.
    Batches of up to 8, prefill in chunks of 256 and prefix reuse are the point
    of this test, so shapes differ from the clean run and the near-tie reading
    applies. How often it was needed is printed.
    """
    rng = random.Random(8)
    work = [(f"r{i}", rng.randrange(N_IMAGES), rng.randrange(5)) for i in range(200)]
    clean = {}
    for _, s, q in work:
        if (s, q) not in clean:
            clean[(s, q)] = solo(real, s, q, max_tokens=8)
    # Not vacuous: if every image had the same clean answer, a cache that mixed
    # images up would pass. Some questions honestly have one answer for many
    # pictures ("How many people are there?"), so the bar is on the describing
    # question and on the whole set.
    answers = len({tuple(v) for v in clean.values()})
    described = len({tuple(v) for (_, q), v in clean.items() if q == 0})
    print(f"\nclean answers: {answers} different among {len(clean)} image/question "
          f"combinations; {described} different descriptions")
    assert described >= 3 and answers >= N_IMAGES, \
        "the clean answers barely depend on the image: this test could not see a mix-up"

    budget = 4 * ENTRY_BYTES                          # room for 4 of the 10 images
    with Stack(real, prefix_cache=True, image_cache_bytes=budget, max_batch_size=8,
               max_prefill_tokens=256, num_blocks=WIDE_BLOCKS) as st:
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
        stats = st.image_cache.stats()
        tiles, preemptions = st.encoded_tiles(), st.sched.preemption.total
        assert stats.hits > 0 and stats.evictions > 0
        st.leak_check()

    missing = [rid for rid, _, _ in work if got.get(rid) is None]
    assert not missing, f"{len(missing)} of 200 requests did not finish, first: {missing[:5]}"
    differing = [(rid, s, q) for rid, s, q in work if got[rid] != clean[(s, q)]]
    judged: dict[tuple, dict] = {}
    wrong = []
    for rid, s, q in differing:
        key = (s, q, tuple(got[rid]))
        if key not in judged:
            judged[key] = judge_difference(real, s, q, clean[(s, q)], got[rid])
        if not judged[key]["near_tie"]:
            wrong.append((rid, s, q, judged[key].get("position"), judged[key].get("margin"),
                          judged[key]["why"]))
    print(f"\n200 requests: {200 - len(differing)} identical to the clean run, "
          f"{len(differing) - len(wrong)} differ first at a measured near-tie "
          f"({len(judged)} distinct differences measured), {len(wrong)} wrong; tiles encoded "
          f"{tiles} of {200 * N_TILES} without caches; image cache hits {stats.hits} misses "
          f"{stats.misses} evictions {stats.evictions}; preemptions {preemptions}")
    assert not wrong, f"{len(wrong)} of 200 differ from the clean run at a position that is " \
        f"not a near-tie, first: {wrong[:5]}"


def test_budget_eviction_and_reencode_gives_identical_vectors(real):
    """Plan test 10. The repeat runs alone with the same settings as the first
    time, so the two runs have the same shapes: strict."""
    with Stack(real, image_cache_bytes=2 * ENTRY_BYTES) as st:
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
        assert not torch.equal(first[1], first[2]), "two images have the same vectors"
        before = list(st.sched.finished[0].output_ids)

        st.add("again", 1, 0, max_tokens=4)
        st.run()
        assert st.encoded_tiles() == 4 * N_TILES, "the evicted image was not re-encoded"
        assert torch.equal(st.image_cache.peek(image_key(1)), first[1]), \
            "re-encoding the same pixels gave different vectors"
        same_tokens(real, 1, 0, before, list(st.sched.finished[-1].output_ids))
        st.leak_check()


@pytest.mark.parametrize("has_pixels", [True, False])
def test_lazy_skip_then_kv_evicted_reencodes_and_answers_correctly(real, has_pixels):
    """
    Plan test 12. The repeat is the same prompt, so the shared part runs to
    the end of it (see LONG_QUESTION for why that matters).

    "b" prefills only the tail of its prompt on top of cached KV: near-tie
    reading. "c" loses that KV before admission, is encoded after all and
    prefills its whole prompt alone, which is the clean run's shape: strict.
    """
    want = solo(real, 1, LONG)
    with Stack(real, prefix_cache=True, lazy_image_encode=True, max_prefill_tokens=8192) as st:
        assert len(st.tok.encode_text(LONG_QUESTION)) >= 2 * BLOCK_SIZE
        st.add("warm", 1, LONG)
        same_tokens(real, 1, LONG, want, st.run()["warm"])
        tiles = st.encoded_tiles()

        # Lazy skip that holds: cached KV covers the image, nothing is encoded.
        b = st.add("b", 1, LONG, with_pixels=False,
                   on_need_pixels=lambda req, im: pytest.fail("asked for pixels on a lazy skip"))
        assert b.images[0].status is ImageStatus.LAZY
        same_or_near_tie(real, 1, LONG, want, st.run()["b"])
        assert st.encoded_tiles() == tiles
        assert b.prefix_cached_tokens > b.images[0].last_pos, "cached KV did not cover the image"

        # Lazy skip whose KV is evicted before admission: back through the encode queue.
        asked = []

        def need(req, im):
            asked.append(req.request_id)
            st.sched.provide_pixels(req.request_id, im.key, pixels(1))

        c = st.add("c", 1, LONG, with_pixels=has_pixels, on_need_pixels=need)
        assert c.images[0].status is ImageStatus.LAZY
        st.prefix.clear()
        same_tokens(real, 1, LONG, want, st.run()["c"])
        assert c.prefix_cached_tokens == 0
        assert st.encoded_tiles() == tiles + N_TILES
        assert asked == ([] if has_pixels else ["c"])
        assert st.sched.encode_stage.snapshot()["lazy_requeues_total"] == 1
        st.leak_check()


def test_forced_preemption_recomputes_the_image_prefix(real):
    """
    Plan test 11 on real weights: preempted mid-decode, recomputed from the
    pinned vectors. Two requests in the batch, prefill in chunks of 64 and a
    recompute are the point, so shapes differ from the clean run: near-tie
    reading. A recompute that spliced the wrong vectors, or none, would change
    the answer from the preemption point on at positions that are not ties.
    """
    want = {f"r{s}": solo(real, s, 0, max_tokens=48) for s in (1, 2)}
    assert want["r1"] != want["r2"]
    with Stack(real, image_cache_bytes=16 * ENTRY_BYTES, max_prefill_tokens=64) as st:
        r1 = st.add("r1", 1, 0, max_tokens=48)
        st.add("r2", 2, 0, max_tokens=48)
        while len(r1.output_ids) < 10:
            st.sched.step()
        st.sched._preempt(r1)
        got = st.run()
        assert st.sched.preemption.total == 1
        assert set(got) == set(want)
        for s in (1, 2):
            same_or_near_tie(real, s, 0, want[f"r{s}"], got[f"r{s}"])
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
