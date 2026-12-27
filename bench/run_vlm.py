"""
Image-serving experiments E1 to E6 (docs/vlm/PREDICTIONS.md), one entry point.

    python3 bench/run_vlm.py E1 --dry-run                      # no GPU, no model
    python3 bench/run_vlm.py E4 --engine ours --weights W --images D --tag L40S
    python3 bench/run_vlm.py E6 --engine vllm --weights W --images D --tag L40S
    python3 bench/run_vlm.py all --list                        # print every point

WHAT A RUN IS
-------------
An experiment is a list of POINTS. A point is one workload sent to one server
configuration: "25% of requests carry an image, 4 requests per second, no cap on
encoder work per step". Points that need the same server configuration form a
GROUP, and the server is started once per group.

Every point writes its own file,

    results/vlm/<experiment>/<tag>/<arm>/<point>.json

as soon as it finishes, so an interrupted job loses one point. Starting the same
command again skips every point whose file is already complete (`--force`
reruns them). That is the whole resume mechanism, and it is why the sbatch files
can simply be resubmitted.

THE FOUR WAYS A POINT SENDS REQUESTS
------------------------------------
  probe       one request at a time, nothing else running. Answers "what does
              one request cost" (E1) and "how many positions were reused" (E5).
  chat        like probe, but each chat's follow-up turns carry the server's
              own earlier replies as history, so the prefix cache sees exactly
              the tokens it stored.
  open_loop   requests dispatched on a schedule fixed in advance, whether or
              not earlier ones have finished (bench/loadgen.py). Answers "what
              happens under load" (E2, E3, E4).
  legibility  probe with generated pictures of text, scored by exact match.

Requests are built by one shared builder (bench/loadgen.py
`build_image_messages`) for both engines: OpenAI chat `image_url` parts carrying
base64 data URLs, plus `mm_processor_kwargs` when a point changes
`longest_edge`.

WHAT IS RECORDED PER REQUEST
----------------------------
Client side: time to first token, total latency, gaps between tokens, outcome.
Server side, when the server reports it: prompt tokens, completion tokens and
prefix-cache reuse (`usage`), and per-request image statistics (`mm`: tiles,
stage timers, image-cache hit or miss). Around every point the server's
`/metrics` is read before and after, and both snapshots are stored. A value the
server does not report is null, never zero.

DRY RUN
-------
`--dry-run` replaces the server with `StubServer`, an in-process stand-in with
no model: it counts prompt positions with the real tile arithmetic, keeps a toy
image cache and prefix cache, and answers in the same wire format. Every point
of the experiment still runs (tiny) and writes a file with `"dry_run": true`
under the tag `dry-run`, so a dry-run file can never be mistaken for a
measurement. Images are generated solid-colour PNGs, because the COCO pixels are
not in the repository.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import os
import random
import signal
import struct
import sys
import time
import zlib
from collections import OrderedDict
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # runnable as `python3 bench/run_vlm.py`
    sys.path.insert(0, str(REPO_ROOT))

from bench import driver_common as dc  # noqa: E402
from bench.loadgen import (  # noqa: E402
    LoadGenConfig,
    Outcome,
    Phase,
    RequestResult,
    RequestSpec,
    arrival_schedule,
    build_image_messages,
    describe,
    image_data_url,
    meets_slo,
    mm_request_extras,
    stationarity,
    stream_one,
    validate_run,
)
from bench.workloads.generator import (  # noqa: E402
    ImageRef,
    ImageRequest,
    ImageWorkload,
    ImageWorkloadConfig,
    generate_image_workload,
    image_cost,
)
from bench.xengine import engines as xe  # noqa: E402
from serving.metrics.artifact import Provenance  # noqa: E402

SCHEMA_VERSION = 1
ARTIFACT_KIND = "vlm_point"
EXPERIMENTS = ("E1", "E2", "E3", "E4", "E5", "E6")
ENGINE_ARMS = {"ours": "ours-mm", "vllm": "vllm-mm"}
MODES = ("probe", "chat", "open_loop", "legibility")
DEFAULT_SEED = 20261225  # the manifest's seed
DEFAULT_MANIFEST = REPO_ROOT / "bench" / "vlm" / "manifest_coco.json"
PREDICTIONS_PATH = REPO_ROOT / "docs" / "vlm" / "PREDICTIONS.md"
DEFAULT_OUT = REPO_ROOT / "results" / "vlm"
DRY_RUN_TAG = "dry-run"

EXIT_OK, EXIT_FAILED, EXIT_INCOMPLETE = 0, 1, 3

# KV bytes per prompt position for SmolVLM2 in fp16: 24 layers x (K and V) x
# 2048 wide x 2 bytes. Used to turn a byte budget into prefix-cache blocks.
KV_BYTES_PER_TOKEN = 24 * 2 * 2048 * 2
GIB = 1024**3
MIB = 1024**2

LEGIBILITY_QUESTION = "What text is written in this image? Reply with the text only."
LEGIBILITY_FONT_PX = (12, 16, 24, 32, 48)
LEGIBILITY_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no 0/O or 1/I pairs
SYSTEM_PROMPT_WORDS = (
    "You are a careful visual assistant. Look at the picture before you answer. "
    "Answer in plain words and keep the answer short. If you are not sure, say so. "
    "Do not invent details that are not visible. Mention colors, counts and positions "
    "only when the question asks for them. "
).split()


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return (struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))


def synthetic_png(width: int, height: int, seed: int) -> bytes:
    """
    A valid solid-colour RGB PNG of the given size, built with the standard
    library only. The colour comes from `seed`, so different seeds give
    different bytes (and therefore different image-cache keys) and the same
    seed always gives the same file. A 640 x 480 image is about 1 kB.
    """
    rgb = hashlib.blake2b(f"vlm-image:{seed}".encode(), digest_size=3).digest()
    row = b"\x00" + rgb * width
    return (b"\x89PNG\r\n\x1a\n"
            + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + _png_chunk(b"IDAT", zlib.compress(row * height, 6))
            + _png_chunk(b"IEND", b""))


def image_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) from PNG or JPEG header bytes; None if neither parses."""
    if data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        w, h = struct.unpack(">II", data[16:24])
        return int(w), int(h)
    if data[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(data):
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if marker in (0xC0, 0xC1, 0xC2):          # start-of-frame
                h, w = struct.unpack(">HH", data[i + 5:i + 9])
                return int(w), int(h)
            if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                i += 2
                continue
            i += 2 + struct.unpack(">H", data[i + 2:i + 4])[0]
    return None


class ImageSource:
    """
    Turns a manifest entry into the data URL that goes on the wire.

    Real mode reads `images_dir/<file_name>` and checks its SHA-256 against the
    manifest, once per image: a wrong or re-encoded file would silently change
    what "the same image" means. Synthetic mode (dry run, tests) generates a PNG
    of the manifest's width and height, which costs the same number of tiles.
    """

    def __init__(self, images_dir: str | Path | None, synthetic: bool = False) -> None:
        if not synthetic and images_dir is None:
            raise ValueError("a real run needs --images (the COCO val2017 directory)")
        self.images_dir = Path(images_dir) if images_dir else None
        self.synthetic = synthetic
        self._urls: dict[int, str] = {}

    def read(self, ref: ImageRef) -> bytes:
        if self.synthetic:
            return synthetic_png(ref.width, ref.height, ref.manifest_index)
        assert self.images_dir is not None
        data = (self.images_dir / ref.file_name).read_bytes()
        got = hashlib.sha256(data).hexdigest()
        if got != ref.sha256:
            raise ValueError(
                f"{ref.file_name}: SHA-256 {got[:16]}... does not match the manifest "
                f"({ref.sha256[:16]}...). The image directory is not the one the manifest "
                "was built from."
            )
        return data

    def data_url(self, ref: ImageRef) -> str:
        if ref.manifest_index not in self._urls:
            self._urls[ref.manifest_index] = image_data_url(self.read(ref))
        return self._urls[ref.manifest_index]


def legibility_image(text: str, font_px: int, width: int = 640, height: int = 480) -> bytes | None:
    """Black `text` at `font_px` on a white canvas, as PNG. None without Pillow."""
    try:
        import io

        from PIL import Image, ImageDraw, ImageFont
    except Exception:  # noqa: BLE001 - Pillow absent: the caller falls back
        return None
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=font_px)
    except TypeError:               # Pillow < 10.1 has one fixed default size
        font = ImageFont.load_default()
    box = draw.textbbox((0, 0), text, font=font)
    draw.text(((width - (box[2] - box[0])) // 2, (height - (box[3] - box[1])) // 2),
              text, fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Experiment definitions
# ---------------------------------------------------------------------------


@dataclass
class Point:
    label: str
    group: str
    """Server configuration this point needs. One server start per group."""
    mode: str
    workload: ImageWorkloadConfig | None = None
    params: dict[str, Any] = field(default_factory=dict)
    """The sweep coordinates, for whoever reads the file."""
    rate_rps: float | None = None
    duration_s: float = 150.0
    warmup_s: float = 20.0
    drain_s: float = 10.0
    """Open-loop window. 150 s, because 60 s windows at 1 to 4 requests/s held
    too few arrivals for the steady-state check (FINDINGS V-030)."""
    series: str | None = None
    """Open-loop points with the same series are one rate sweep, lowest rate
    first. Once a point of a series is saturated the higher rates are skipped."""
    engines: tuple[str, ...] = ("ours", "vllm")
    system_prompt_tokens: int | None = None
    ignore_eos: bool = True

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["workload"] = self.workload.as_dict() if self.workload else None
        return d

    def estimate_s(self) -> float:
        if self.mode == "open_loop":
            return self.warmup_s + self.duration_s + self.drain_s + 30.0
        n = self.workload.n_requests if self.workload else 100
        return 10.0 + 1.5 * n


@dataclass
class Experiment:
    name: str
    question: str
    groups: dict[str, dict[str, str]]
    """group -> launch environment for OUR server. vLLM has no such knobs and
    runs every point on one default server."""
    points: list[Point]


def _env(prefix: bool | None = None, image_cache_bytes: int | None = None,
         tile_cap: int | None = None, prefix_max_blocks: int | None = None) -> dict[str, str]:
    env: dict[str, str] = {}
    if prefix is not None:
        env["SERVING_PREFIX_CACHE"] = "1" if prefix else "0"
    if image_cache_bytes is not None:
        env[xe.OURS_ENV_IMAGE_CACHE_BYTES] = str(image_cache_bytes)
    if tile_cap is not None:
        env[xe.OURS_ENV_MAX_ENCODE_TILES] = str(tile_cap)
    if prefix_max_blocks is not None:
        env["SERVING_PREFIX_CACHE_MAX_BLOCKS"] = str(prefix_max_blocks)
    return env


# Both caches off: a point then measures the full cost of every request, and an
# image that an earlier point happened to send cannot be warm in a later one.
COLD = _env(prefix=False, image_cache_bytes=0)

E2_FRACTIONS = (0.0, 0.10, 0.25, 0.50, 1.0)
E2_DEFAULT_RATES: dict[float, tuple[float, ...]] = {
    # Chosen after the first E2 run (FINDINGS V-030) so that each series reaches
    # its saturation point: text saturated between 16 and 32 requests/s, and no
    # image mix had saturated at the old top rates.
    0.0: (8, 16, 24, 32),
    0.10: (4, 8, 16, 24),
    0.25: (2, 4, 8, 12, 16),
    0.50: (1, 2, 4, 8, 12),
    1.0: (1, 2, 4, 6, 8),
}


def _wl(**kw: Any) -> ImageWorkloadConfig:
    return ImageWorkloadConfig(**kw)


def _pct(x: float) -> str:
    return f"{round(x * 100):d}"


def _rate_label(r: float) -> str:
    return f"{r:g}".replace(".", "p")


def _load_points(prefix: str, group: str, fraction: float, rates: tuple[float, ...],
                 wl: ImageWorkloadConfig, params: dict[str, Any],
                 engines: tuple[str, ...] = ("ours", "vllm")) -> list[Point]:
    return [
        Point(
            label=f"{prefix}_r{_rate_label(r)}", group=group, mode="open_loop",
            workload=replace(wl, image_fraction=fraction), rate_rps=float(r),
            params={**params, "image_fraction": fraction, "rate_rps": float(r)},
            series=prefix, engines=engines,
        )
        for r in sorted(rates)
    ]


def _e1_points(group: str) -> list[Point]:
    pts = [Point("text50", group, "probe",
                 _wl(n_requests=20, image_fraction=0.0, text_prompt_words=17),
                 params={"what": "text-only baseline, about 50 prompt tokens"})]
    for edge in (384, 768, 1152, 1536):
        pts.append(Point(f"edge{edge}", group, "probe",
                         _wl(n_requests=20, longest_edge=edge),
                         params={"longest_edge": edge, "images_per_request": 1}))
    return pts


def build_experiment(name: str, rates: tuple[float, ...] | None = None) -> Experiment:
    """The points of one experiment. `rates` overrides every open-loop rate list."""
    if name == "E1":
        pts = _e1_points("cold")
        for k in (2, 4):
            pts.append(Point(f"count{k}", "cold", "probe",
                             _wl(n_requests=12, images_per_request=k),
                             params={"longest_edge": 1536, "images_per_request": k},
                             engines=("ours",)))   # the vLLM arm allows one image
        for edge in (384, 768, 1152, 1536):
            pts.append(Point(f"legib_edge{edge}", "cold", "legibility",
                             _wl(n_requests=100, longest_edge=edge, max_tokens=16),
                             params={"longest_edge": edge, "font_px": list(LEGIBILITY_FONT_PX)},
                             ignore_eos=False))
        return Experiment(name, "What does one image cost, by stage?", {"cold": COLD}, pts)

    if name == "E2":
        group = "nocap_cold"
        pts = []
        for f in E2_FRACTIONS:
            pts += _load_points(f"img{_pct(f)}", group, f, rates or E2_DEFAULT_RATES[f],
                                _wl(), {"tile_cap": "none"})
        return Experiment(name, "How does a growing share of image requests affect everyone?",
                          {group: {**COLD, **_env(tile_cap=0)}}, pts)

    if name == "E3":
        groups, pts = {}, []
        for cap in (0, 13, 4, 1):
            g = "cap_none" if cap == 0 else f"cap{cap}"
            groups[g] = {**COLD, **_env(tile_cap=cap)}
            pts += _load_points(f"{g}_img25", g, 0.25, rates or (2, 4, 8), _wl(),
                                {"tile_cap": "none" if cap == 0 else cap}, engines=("ours",))
        return Experiment(name, "How should the encoder and the language model share one GPU?",
                          groups, pts)

    if name == "E4":
        groups = {
            "budget2g": _env(prefix=False, image_cache_bytes=2 * GIB),
            "budget64m": _env(prefix=False, image_cache_bytes=64 * MIB),
        }
        pts = []
        plan = (("budget2g", (0.0, 0.25, 0.5, 0.75, 0.95), (0.0, 0.5, 0.95)),
                ("budget64m", (0.95,), (0.95,)))
        for g, hit_rates, load_hits in plan:
            for h in hit_rates:
                pts.append(Point(
                    f"{g}_hit{_pct(h)}_probe", g, "probe",
                    _wl(n_requests=40, repeat_mode="fixed", repeat_rate=h, repeat_pool=10),
                    params={"repeat_rate": h, "popular_set": 10,
                            "image_cache_bytes": int(groups[g][xe.OURS_ENV_IMAGE_CACHE_BYTES])},
                    engines=("ours",)))
            for h in load_hits:
                pts += _load_points(
                    f"{g}_hit{_pct(h)}", g, 1.0, rates or (2, 4, 8, 12),
                    _wl(repeat_mode="fixed", repeat_rate=h, repeat_pool=10),
                    {"repeat_rate": h, "popular_set": 10,
                     "image_cache_bytes": int(groups[g][xe.OURS_ENV_IMAGE_CACHE_BYTES])},
                    engines=("ours",))
        return Experiment(name, "What does the image cache buy as hit rate rises?", groups, pts)

    if name == "E5":
        budget = 4 * GIB
        groups = {
            "prefix_only": _env(prefix=True, image_cache_bytes=0),
            "h2h_prefix": _env(prefix=True, image_cache_bytes=0,
                               prefix_max_blocks=budget // (KV_BYTES_PER_TOKEN * xe.KV_BLOCK_SIZE)),
            "h2h_image": _env(prefix=False, image_cache_bytes=budget),
            # Lazy mode: look the prefix cache up before encoding, and skip the
            # encoder when cached KV already covers the image. Added after the
            # first E5 run showed that a prefix hit without it still encodes
            # (FINDINGS V-031).
            "prefix_lazy": {**_env(prefix=True, image_cache_bytes=0),
                            xe.OURS_ENV_IMAGE_CACHE_LAZY: "1"},
            "h2h_prefix_lazy": {**_env(prefix=True, image_cache_bytes=0,
                                       prefix_max_blocks=budget // (
                                           KV_BYTES_PER_TOKEN * xe.KV_BLOCK_SIZE)),
                                xe.OURS_ENV_IMAGE_CACHE_LAZY: "1"},
        }
        o = ("ours",)
        pts = [
            Point("chat", "prefix_only", "chat", _wl(n_requests=40, turns=4),
                  params={"what": "4-turn chats; follow-ups carry the server's replies"},
                  engines=o),
            Point("image_first_newq", "prefix_only", "probe",
                  _wl(n_requests=40, repeat_mode="fixed", repeat_rate=0.5),
                  params={"what": "same image, new question, image first"}, engines=o),
            Point("text_first_newq", "prefix_only", "probe",
                  _wl(n_requests=40, repeat_mode="fixed", repeat_rate=0.5,
                      image_position="text_first"),
                  params={"what": "same image, new question, question first"}, engines=o),
            Point("after_system", "prefix_only", "probe", _wl(n_requests=20),
                  params={"what": "new image after a shared 200-token system prompt"},
                  system_prompt_tokens=200, engines=o),
        ]
        pts += [
            Point("chat_lazy", "prefix_lazy", "chat", _wl(n_requests=40, turns=4),
                  params={"what": "4-turn chats with lazy image encoding"}, engines=o),
            Point("image_first_newq_lazy", "prefix_lazy", "probe",
                  _wl(n_requests=40, repeat_mode="fixed", repeat_rate=0.5),
                  params={"what": "same image, new question, image first, lazy"}, engines=o),
        ]
        for g in ("h2h_prefix", "h2h_image", "h2h_prefix_lazy"):
            pts.append(Point(
                g, g, "probe",
                _wl(n_requests=1000, repeat_mode="zipf", popular_set=1000, max_tokens=16),
                params={"what": "1,000 images, Zipf popularity, one cache under a 4 GiB budget",
                        "budget_bytes": budget, "cache": g.split("_")[1]}, engines=o))
        return Experiment(name, "When does the prefix cache reuse an image's KV?", groups, pts)

    if name == "E6":
        g = "defaults"
        pts = _e1_points(g)
        lo, hi = (rates[0], rates[-1]) if rates else (2.0, 8.0)
        pts += _load_points("img25", g, 0.25, (lo, hi) if hi != lo else (lo,), _wl(),
                            {"what": "two E2 points: low load and near saturation"})
        return Experiment(name, "How does vLLM compare on E1 and two E2 points?", {g: {}}, pts)

    raise KeyError(f"unknown experiment {name!r}; expected one of {EXPERIMENTS}")


def shrink_for_dry_run(p: Point) -> Point:
    """The same point, small enough to finish in a fraction of a second."""
    wl = p.workload
    if wl is not None:
        n = {"chat": 2 * wl.turns, "legibility": len(LEGIBILITY_FONT_PX)}.get(p.mode, 6)
        wl = replace(wl, n_requests=min(wl.n_requests, n), max_tokens=min(wl.max_tokens, 4))
    return replace(p, workload=wl, rate_rps=100.0 if p.mode == "open_loop" else p.rate_rps,
                   duration_s=0.08, warmup_s=0.02, drain_s=0.02)


# ---------------------------------------------------------------------------
# Building requests
# ---------------------------------------------------------------------------


def system_prompt_text(target_tokens: int, tokenizer: Any = None) -> tuple[str, dict[str, Any]]:
    """
    A fixed English system prompt of about `target_tokens` tokens.

    With a tokenizer (a `tokenizers.Tokenizer`) words are added until the text
    is at least that many tokens, and the measured count is recorded. Without
    one the length is an estimate and the record says so, because the E5
    prediction for this case ("exactly 192 positions reused") is about an exact
    position count.
    """
    words: list[str] = []
    measured = None
    if tokenizer is not None:
        while True:
            words.append(SYSTEM_PROMPT_WORDS[len(words) % len(SYSTEM_PROMPT_WORDS)])
            measured = len(tokenizer.encode(" ".join(words), add_special_tokens=False).ids)
            if measured >= target_tokens:
                break
    else:
        n = max(1, round(target_tokens / 1.3))
        words = [SYSTEM_PROMPT_WORDS[i % len(SYSTEM_PROMPT_WORDS)] for i in range(n)]
    return " ".join(words), {"target_tokens": target_tokens, "measured_tokens": measured,
                             "exact": measured is not None, "words": len(words)}


def load_tokenizer(weights: str | None) -> Any:
    """`<weights>/tokenizer.json` through the `tokenizers` library, or None."""
    if not weights:
        return None
    path = Path(weights) / "tokenizer.json"
    if not path.exists():
        return None
    try:
        from tokenizers import Tokenizer

        return Tokenizer.from_file(str(path))
    except Exception:  # noqa: BLE001 - optional: absence is recorded, not fatal
        return None


def request_tags(req: ImageRequest) -> dict[str, Any]:
    return {
        "kind": req.kind,
        "workload_request_id": req.request_id,
        "images": [
            {"file_name": im.file_name, "sha256": im.sha256, "is_repeat": im.is_repeat,
             "tiles": im.tiles, "image_tokens": im.image_tokens,
             "expansion_len": im.expansion_len}
            for im in req.images
        ],
        "any_repeat": any(im.is_repeat for im in req.images),
        "image_position": req.image_position,
        "longest_edge": req.longest_edge,
        "conversation_id": req.conversation_id,
        "turn_index": req.turn_index,
    }


def spec_for_request(
    req: ImageRequest,
    source: ImageSource,
    intended_send_time: float = 0.0,
    phase: str = Phase.STEADY,
    history: list[dict[str, Any]] | None = None,
) -> RequestSpec:
    """One generated request as a load-generator spec, images inlined."""
    messages = build_image_messages(
        req.question,
        [source.data_url(im) for im in req.images],
        position=req.image_position,
        system=req.system_prompt if not history else None,
        history=history or (),
    )
    return RequestSpec(
        request_id=req.index,
        intended_send_time=intended_send_time,
        prompt=req.question,
        max_tokens=req.max_tokens,
        phase=phase,
        messages=messages,
        extra_body=mm_request_extras(req.longest_edge) or None,
        tags=request_tags(req),
    )


def legibility_specs(point: Point, seed: int, synthetic: bool) -> tuple[list[RequestSpec], dict]:
    """Pictures of short random strings at several font sizes, one per request."""
    wl = point.workload
    assert wl is not None
    rng = random.Random(f"legibility:{seed}")
    specs: list[RequestSpec] = []
    drawn = 0
    for i in range(wl.n_requests):
        text = "".join(rng.choice(LEGIBILITY_ALPHABET) for _ in range(6))
        px = LEGIBILITY_FONT_PX[i % len(LEGIBILITY_FONT_PX)]
        data = None if synthetic else legibility_image(text, px)
        if data is None:
            data = synthetic_png(640, 480, 10_000_000 + i)
        else:
            drawn += 1
        tiles, tokens, expansion = image_cost(640, 480, wl.longest_edge)
        specs.append(RequestSpec(
            request_id=i, intended_send_time=0.0, prompt=LEGIBILITY_QUESTION,
            max_tokens=wl.max_tokens,
            messages=build_image_messages(LEGIBILITY_QUESTION, [image_data_url(data)]),
            extra_body=mm_request_extras(wl.longest_edge) or None,
            tags={"kind": "legibility", "expected_text": text, "font_px": px,
                  "images": [{"file_name": f"legibility_{i:03d}.png",
                              "sha256": hashlib.sha256(data).hexdigest(), "is_repeat": False,
                              "tiles": tiles, "image_tokens": tokens,
                              "expansion_len": expansion}],
                  "any_repeat": False, "image_position": "image_first",
                  "longest_edge": wl.longest_edge, "conversation_id": None, "turn_index": 0},
        ))
    return specs, {"n": len(specs), "rendered_with_pillow": drawn,
                   "note": None if drawn == len(specs) else
                   "some pictures are blank placeholders (dry run or Pillow missing); "
                   "exact-match scores from this file mean nothing"}


# ---------------------------------------------------------------------------
# The stub server (dry run)
# ---------------------------------------------------------------------------


class StubServer:
    """
    An in-process stand-in for an image-serving endpoint. No model, no socket.

    It exists so that the whole benchmark path (request building, streaming
    client, per-request records, metric scrapes, artifact writing) can be run
    and tested with no GPU. It is also the executable form of the contract the
    real server has to meet: the response fields it emits are the ones this
    driver reads.

    What it models, deliberately crudely:
      prompt positions   one per word of text, plus the real tile arithmetic
                         for each image (serving/multimodal/tiles.py)
      image cache        least-recently-used, byte budget from the launch
                         environment, keyed on the uploaded bytes and
                         longest_edge
      prefix cache       longest shared prefix with a recent prompt, rounded
                         down to whole 16-position blocks
    `flavor="vllm"` drops the `mm` object and the image section of `/metrics`,
    which is what a server that reports neither looks like.
    """

    BLOCK = 16
    TOKEN_DELAY_S = 0.0002

    def __init__(self, env: dict[str, str] | None = None, flavor: str = "ours") -> None:
        env = env or {}
        self.flavor = flavor
        self.prefix_cache = env.get("SERVING_PREFIX_CACHE", "1") != "0"
        self.image_cache_bytes = int(env.get(xe.OURS_ENV_IMAGE_CACHE_BYTES, str(2 * GIB)))
        self.tile_cap = int(env.get(xe.OURS_ENV_MAX_ENCODE_TILES, "0"))
        self.images: OrderedDict[tuple[str, int | None], int] = OrderedDict()
        self.image_bytes = 0
        self.prompts: list[tuple[Any, ...]] = []
        self.counters = {
            "requests": 0, "image_requests": 0, "image_cache_hits": 0,
            "image_cache_misses": 0, "image_cache_evictions": 0, "tiles_encoded": 0,
            "cache_blocks_reused": 0, "cache_blocks_required": 0,
        }
        self.bodies: list[dict[str, Any]] = []

    # -- the model of a request ----------------------------------------------

    def _keys(self, body: dict[str, Any]) -> tuple[list[Any], list[dict[str, Any]]]:
        kwargs = body.get("mm_processor_kwargs") or {}
        edge = (kwargs.get("size") or {}).get("longest_edge") or kwargs.get("longest_edge")
        keys: list[Any] = ["<bos>"]
        images: list[dict[str, Any]] = []
        for m in body.get("messages", []):
            keys.append(("role", m.get("role")))
            content = m.get("content")
            parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
            for part in parts or []:
                if part.get("type") == "text":
                    keys.extend(part.get("text", "").split())
                elif part.get("type") == "image_url":
                    url = part["image_url"]["url"]
                    import base64

                    raw = base64.b64decode(url.split(",", 1)[1])
                    digest = hashlib.sha256(raw).hexdigest()
                    w, h = image_size(raw) or (640, 480)
                    tiles, tokens, expansion = image_cost(w, h, edge)
                    keys.extend((digest, edge, i) for i in range(expansion))
                    images.append({"key": (digest, edge), "tiles": tiles, "image_tokens": tokens})
        return keys, images

    def _lookup_image(self, key: tuple[str, int | None], tokens: int) -> bool:
        if self.image_cache_bytes <= 0:
            self.counters["image_cache_misses"] += 1
            return False
        if key in self.images:
            self.images.move_to_end(key)
            self.counters["image_cache_hits"] += 1
            return True
        self.counters["image_cache_misses"] += 1
        size = tokens * 2048 * 2
        if size <= self.image_cache_bytes:
            self.images[key] = size
            self.image_bytes += size
            while self.image_bytes > self.image_cache_bytes:
                _, freed = self.images.popitem(last=False)
                self.image_bytes -= freed
                self.counters["image_cache_evictions"] += 1
        return False

    def _reused(self, keys: list[Any]) -> int:
        if not self.prefix_cache:
            return 0
        best = 0
        for old in self.prompts:
            n = 0
            for a, b in zip(keys, old, strict=False):
                if a != b:
                    break
                n += 1
            best = max(best, n)
        return (best // self.BLOCK) * self.BLOCK

    def respond(self, body: dict[str, Any]) -> tuple[float, list[bytes]]:
        """(seconds before the first token, the SSE events) for one request."""
        self.bodies.append(body)
        keys, images = self._keys(body)
        cached = self._reused(keys)
        hits = misses = tiles_encoded = 0
        for im in images:
            if self._lookup_image(im["key"], im["image_tokens"]):
                hits += 1
            else:
                misses += 1
                tiles_encoded += im["tiles"]
        n_out = int(body.get("max_tokens", 4)) if body.get("ignore_eos", False) else min(
            3, int(body.get("max_tokens", 4)))
        reply = [f"t{i}" for i in range(n_out)]
        if self.prefix_cache:
            self.prompts.append(tuple(keys) + (("role", "assistant"),) + tuple(reply))
            self.prompts = self.prompts[-64:]

        c = self.counters
        c["requests"] += 1
        c["image_requests"] += 1 if images else 0
        c["tiles_encoded"] += tiles_encoded
        c["cache_blocks_required"] += len(keys) // self.BLOCK
        c["cache_blocks_reused"] += cached // self.BLOCK

        usage: dict[str, Any] = {
            "prompt_tokens": len(keys), "completion_tokens": n_out,
            "total_tokens": len(keys) + n_out,
            "prompt_tokens_details": {"cached_tokens": cached},
        }
        final: dict[str, Any] = {"choices": [], "usage": usage}
        if self.flavor == "ours" and images:
            final["mm"] = {
                "images": len(images),
                "tiles": sum(im["tiles"] for im in images),
                "image_tokens": sum(im["image_tokens"] for im in images),
                "image_cache_hits": hits,
                "image_cache_misses": misses,
                "preprocess_ms": 2.0 * misses,
                "encode_wait_ms": 0.0,
                "encode_ms": 1.5 * tiles_encoded,
                "prefill_ms": 0.02 * (len(keys) - cached),
            }

        def event(obj: dict[str, Any]) -> bytes:
            return f"data: {json.dumps(obj)}\n\n".encode()

        events = [event({"choices": [{"index": 0, "delta": {"content": tok + " "},
                                      "finish_reason": None}]}) for tok in reply]
        events.append(event({"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}))
        events.append(event(final))
        events.append(b"data: [DONE]\n\n")
        return 0.001 + 0.0002 * tiles_encoded, events

    # -- what the driver talks to --------------------------------------------

    def metrics(self) -> dict[str, Any]:
        c = self.counters
        out: dict[str, Any] = {
            "server": {"requests_total": c["requests"]},
            "scheduler": {"running": 0, "waiting": 0, "preemptions_total": 0,
                          "cache_blocks_reused": c["cache_blocks_reused"],
                          "cache_blocks_required": c["cache_blocks_required"]},
        }
        if self.flavor == "ours":
            out["multimodal"] = {
                "image_requests_total": c["image_requests"],
                "tiles_encoded_total": c["tiles_encoded"],
                "max_encode_tiles_per_step": self.tile_cap,
                "image_cache": {
                    "hits_total": c["image_cache_hits"],
                    "misses_total": c["image_cache_misses"],
                    "evictions_total": c["image_cache_evictions"],
                    "bytes_used": self.image_bytes,
                    "bytes_budget": self.image_cache_bytes,
                    "entries": len(self.images),
                },
            }
        return out

    def transport(self) -> httpx.AsyncBaseTransport:
        stub = self

        class _Transport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                await request.aread()
                first, events = stub.respond(json.loads(request.content))

                async def gen():
                    await asyncio.sleep(first)
                    for ev in events:
                        yield ev
                        await asyncio.sleep(stub.TOKEN_DELAY_S)

                return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                      content=gen())

        return _Transport()


# ---------------------------------------------------------------------------
# Running one point
# ---------------------------------------------------------------------------


@dataclass
class Target:
    """Where requests go and how the server's counters are read."""

    chat_url: str
    model: str
    client: httpx.AsyncClient
    scrape: Any                     # () -> dict, one /metrics snapshot
    normalize: Any                  # (before, after) -> normalized counters
    launch: dict[str, Any]
    server_version: str | None = None


def numeric_delta(before: Any, after: Any) -> Any:
    """after - before for every numeric leaf present in both; None otherwise."""
    if isinstance(after, dict):
        b = before if isinstance(before, dict) else {}
        return {k: numeric_delta(b.get(k), v) for k, v in after.items()}
    ok = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
    return (after - before) if ok(before) and ok(after) else None


def _loadgen_cfg(point: Point, target: Target, seed: int, slo: tuple[float, float],
                 timeout_s: float, capture_text: bool) -> LoadGenConfig:
    return LoadGenConfig(
        url=target.chat_url, model=target.model,
        rate_rps=point.rate_rps or 1.0,
        duration_s=point.duration_s, warmup_s=point.warmup_s, drain_s=point.drain_s,
        seed=seed, slo_ttft_ms=slo[0], slo_itl_ms=slo[1],
        request_timeout_s=timeout_s, ignore_eos=point.ignore_eos,
        name=f"vlm_{point.label}", capture_text=capture_text,
        extra_body={"stream_options": {"include_usage": True}},
    )


async def _send_now(client: Any, spec: RequestSpec, cfg: LoadGenConfig, t0: float
                    ) -> RequestResult:
    """Send one request with its intended time set to this instant (probe modes)."""
    spec = replace(spec, intended_send_time=time.perf_counter() - t0)
    return await stream_one(client, spec, cfg, t0)


async def _run_probe(specs: list[RequestSpec], cfg: LoadGenConfig, client: Any
                     ) -> list[RequestResult]:
    t0 = time.perf_counter()
    return [await _send_now(client, s, cfg, t0) for s in specs]


async def _run_chat(wl: ImageWorkload, source: ImageSource, cfg: LoadGenConfig, client: Any
                    ) -> list[RequestResult]:
    """Chats in order; each follow-up turn carries the server's own replies."""
    t0 = time.perf_counter()
    results: list[RequestResult] = []
    history: list[dict[str, Any]] = []
    for req in wl.requests:
        if req.turn_index == 0:
            history = []
        spec = spec_for_request(req, source, history=history)
        res = await _send_now(client, spec, cfg, t0)
        results.append(res)
        assert spec.messages is not None
        history = list(spec.messages) + [
            {"role": "assistant", "content": (res.text or "").strip() or "(no reply)"}]
    return results


def _loadgen_view(run: Any, cfg: LoadGenConfig) -> dict[str, Any]:
    """
    The load generator's own verdict on an open-loop point: was the schedule
    kept (dispatch drift), was the window steady, and what got through. The
    same functions and definitions `bench.loadgen.analyze` uses, over the
    steady window only.
    """
    steady = [r for r in run.results if r.spec.phase == Phase.STEADY]
    window_s = max(1e-9, cfg.duration_s)
    stat = stationarity(run.inflight_samples, cfg.steady_start_s, cfg.steady_end_s,
                        cfg.stationarity_tolerance)
    n_met = sum(1 for r in steady if meets_slo(r, cfg)[0])
    n_done = sum(1 for r in steady if r.outcome == Outcome.COMPLETED)
    return {
        "scalars": {
            "offered_load_rps": cfg.rate_rps,
            "completed_rps": n_done / window_s,
            "goodput_rps": n_met / window_s,
            "slo_attainment": (n_met / len(steady)) if steady else 0.0,
            "output_tok_s": sum(r.output_tokens for r in steady) / window_s,
        },
        "window": {
            "warmup_s": cfg.warmup_s, "steady_start_s": cfg.steady_start_s,
            "steady_end_s": cfg.steady_end_s, "drain_s": cfg.drain_s,
            "duration_s": cfg.duration_s, "wall_seconds": run.wall_seconds,
            "requests_warmup": sum(1 for r in run.results if r.spec.phase == Phase.WARMUP),
            "requests_steady": len(steady),
            "requests_drain": sum(1 for r in run.results if r.spec.phase == Phase.DRAIN),
        },
        "validity": validate_run(run.results, cfg, stat).as_dict(),
        "stationarity": stat,
        "slo": {"ttft_ms": cfg.slo_ttft_ms, "tpot_ms": cfg.slo_itl_ms,
                "definition": "completed AND ttft < slo.ttft_ms AND tpot < slo.tpot_ms"},
        "realized_rate_rps": len(steady) / window_s,
        "latency_origin": "INTENDED dispatch time from the arrival schedule",
    }


def _record(res: RequestResult, with_text: bool) -> dict[str, Any]:
    rec = res.as_dict()
    tags = res.spec.tags or {}
    rec["kind"] = tags.get("kind")
    rec["itl_max_ms"] = max(res.itls_ms) if res.itls_ms else None
    if with_text:
        rec["text"] = res.text
    if tags.get("kind") == "legibility":
        got = (res.text or "").strip().strip(".").upper()
        rec["exact_match"] = got == tags["expected_text"]
    return rec


def _summarize(results: list[RequestResult], records: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-kind views over the steady-phase requests. The records stay the truth."""
    out: dict[str, Any] = {}
    steady = [(r, rec) for r, rec in zip(results, records, strict=True)
              if r.spec.phase == Phase.STEADY]

    def view(rows: list[tuple[RequestResult, dict[str, Any]]]) -> dict[str, Any]:
        def col(key: str) -> list[float]:
            return [float(rec[key]) for _, rec in rows if rec.get(key) is not None]

        itls = [x for r, _ in rows for x in r.itls_ms]
        mm_keys = sorted({k for _, rec in rows for k, v in (rec.get("server_mm") or {}).items()
                          if isinstance(v, (int, float)) and not isinstance(v, bool)})
        outcomes: dict[str, int] = {}
        for r, _ in rows:
            outcomes[r.outcome] = outcomes.get(r.outcome, 0) + 1
        return {
            "n": len(rows),
            "outcomes": outcomes,
            "ttft_ms": describe(col("ttft_ms"), "ttft_ms"),
            "e2e_ms": describe(col("e2e_ms"), "e2e_ms"),
            "tpot_ms": describe(col("tpot_ms"), "tpot_ms"),
            "itl_ms": describe(itls, "itl_ms"),
            "prompt_tokens": describe(col("prompt_tokens"), "prompt_tokens"),
            "cached_tokens": describe(col("cached_tokens"), "cached_tokens"),
            "server_mm": {
                k: describe([float(rec["server_mm"][k]) for _, rec in rows
                             if isinstance((rec.get("server_mm") or {}).get(k), (int, float))],
                            k)
                for k in mm_keys
            },
        }

    out["all"] = view(steady)
    for kind in sorted({rec["kind"] for _, rec in steady if rec.get("kind")}):
        out[kind] = view([x for x in steady if x[1].get("kind") == kind])
    image_rows = [x for x in steady if (x[0].spec.tags or {}).get("images")]
    if image_rows:
        out["image_first_send"] = view(
            [x for x in image_rows if not x[0].spec.tags["any_repeat"]])
        out["image_repeat"] = view([x for x in image_rows if x[0].spec.tags["any_repeat"]])
    follow = [x for x in steady if ((x[0].spec.tags or {}).get("turn_index") or 0) > 0]
    if follow:
        out["follow_up_turns"] = view(follow)
    scored = [rec["exact_match"] for _, rec in steady if "exact_match" in rec]
    if scored:
        by_px: dict[str, list[bool]] = {}
        for r, rec in steady:
            if "exact_match" in rec:
                by_px.setdefault(str(r.spec.tags["font_px"]), []).append(rec["exact_match"])
        out["legibility"] = {
            "n": len(scored), "exact_match_rate": sum(scored) / len(scored),
            "by_font_px": {k: {"n": len(v), "exact_match_rate": sum(v) / len(v)}
                           for k, v in sorted(by_px.items(), key=lambda kv: int(kv[0]))},
        }
    return out


def point_fingerprint(point: Point, seed: int, arm: str, dry_run: bool) -> str:
    blob = json.dumps({"point": point.as_dict(), "seed": seed, "arm": arm, "dry_run": dry_run},
                      sort_keys=True, default=str)
    return hashlib.blake2b(blob.encode(), digest_size=12).hexdigest()


async def run_point(
    point: Point,
    target: Target,
    *,
    experiment: Experiment,
    arm: str,
    seed: int,
    manifest: dict[str, Any],
    source: ImageSource,
    image_offset: int,
    dry_run: bool,
    provenance: dict[str, Any],
    group_env: dict[str, str],
    tokenizer: Any = None,
    slo: tuple[float, float] = (2000.0, 100.0),
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Run one point and return its artifact (a plain dict, already complete)."""
    assert point.mode in MODES, point.mode
    wl_cfg = point.workload
    assert wl_cfg is not None
    capture = point.mode in ("chat", "legibility")
    cfg = _loadgen_cfg(point, target, seed, slo, timeout_s, capture)
    extra: dict[str, Any] = {}

    system_info = None
    if point.system_prompt_tokens:
        text, system_info = system_prompt_text(point.system_prompt_tokens, tokenizer)
        wl_cfg = replace(wl_cfg, system_prompt=text)
    wl_cfg = replace(wl_cfg, seed=seed, image_offset=image_offset, name=point.label)

    workload: ImageWorkload | None = None
    times: list[float] = []
    if point.mode == "open_loop":
        times = arrival_schedule(cfg.rate_rps, cfg.horizon_s, cfg.process, seed)
        wl_cfg = replace(wl_cfg, n_requests=len(times))
    if point.mode == "legibility":
        specs, extra["legibility_images"] = legibility_specs(
            replace(point, workload=wl_cfg), seed, synthetic=dry_run)
        workload_dict: dict[str, Any] = {"name": point.label, "requested": wl_cfg.as_dict(),
                                         "realized": extra["legibility_images"],
                                         "fingerprint": None, "manifest_seed": None}
    else:
        workload = generate_image_workload(wl_cfg, manifest)
        workload_dict = workload.to_dict()
        specs = []
        if point.mode != "chat":
            for i, req in enumerate(workload.requests):
                t = times[i] if times else 0.0
                phase = (Phase.WARMUP if t < cfg.steady_start_s else
                         Phase.STEADY if t < cfg.steady_end_s else Phase.DRAIN
                         ) if times else Phase.STEADY
                specs.append(spec_for_request(req, source, t, phase))

    before = target.scrape()
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    t_wall = time.perf_counter()
    loadgen_view: dict[str, Any] | None = None
    if point.mode == "open_loop":
        run = await dc.open_loop_dispatch(cfg, specs, client=target.client)
        results = run.results
        loadgen_view = _loadgen_view(run, cfg)
    elif point.mode == "chat":
        assert workload is not None
        results = await _run_chat(workload, source, cfg, target.client)
    else:
        results = await _run_probe(specs, cfg, target.client)
    wall = time.perf_counter() - t_wall
    after = target.scrape()

    records = [_record(r, capture) for r in results]
    completed = sum(1 for r in results if r.outcome == Outcome.COMPLETED)
    steady = [r for r in results if r.spec.phase == Phase.STEADY]
    steady_completed = sum(1 for r in steady if r.outcome == Outcome.COMPLETED)
    reasons: list[str] = []
    if completed == 0:
        reasons.append("no request completed")
    if loadgen_view and not loadgen_view["validity"]["valid"]:
        reasons.extend(loadgen_view["validity"]["reasons"])
    if any(r.usage is None for r in results if r.outcome == Outcome.COMPLETED):
        reasons.append("the server sent no `usage` for some completed requests; "
                       "prompt and cached token counts are missing for them")
    if dry_run:
        reasons.append("dry run against a stub server: not a measurement")

    def itl_samples(kind: str) -> list[float]:
        return [round(x, 3) for r in steady if (r.spec.tags or {}).get("kind") == kind
                for x in r.itls_ms]

    return {
        "schema_version": SCHEMA_VERSION,
        "kind": ARTIFACT_KIND,
        "experiment": experiment.name,
        "question": experiment.question,
        "point": point.label,
        "mode": point.mode,
        "engine": xe.get_mm_arm(arm).engine,
        "arm": arm,
        "dry_run": dry_run,
        "status": "complete" if completed else "failed",
        "fingerprint": point_fingerprint(point, seed, arm, dry_run),
        "seed": seed,
        "started_utc": started,
        "wall_seconds": wall,
        "provenance": provenance,
        "prediction": prediction_for(experiment.name),
        "config": {
            "point": point.as_dict(),
            "params": point.params,
            "group": point.group,
            "server_env_requested": group_env,
            "image_offset": image_offset,
            "images_synthetic": source.synthetic,
            "system_prompt": system_info,
            "loadgen": cfg.as_dict(),
            "request_format": {
                "image": "OpenAI chat image_url content part, base64 data URL of the file bytes",
                "longest_edge": "mm_processor_kwargs.size.longest_edge, omitted at the default",
                "stream_options": {"include_usage": True},
            },
            **extra,
        },
        "workload": workload_dict,
        "server": {
            "version": target.server_version,
            "launch": target.launch,
            "metrics_before": before,
            "metrics_after": after,
            "metrics_delta": numeric_delta(before, after),
            "counters": target.normalize(before, after),
        },
        "requests": records,
        "samples": {"itl_ms_text": itl_samples("text"), "itl_ms_image": itl_samples("image")},
        "summary": {
            **_summarize(results, records),
            "requests_total": len(results),
            "requests_completed": completed,
            "steady_requests": len(steady),
            "steady_completed_fraction": (steady_completed / len(steady)) if steady else None,
        },
        "loadgen": loadgen_view,
        "validity": {"valid": not reasons, "reasons": reasons},
    }


# ---------------------------------------------------------------------------
# Artifact schema, provenance, files
# ---------------------------------------------------------------------------

REQUIRED_TOP = {
    "schema_version": int, "kind": str, "experiment": str, "point": str, "mode": str,
    "engine": str, "arm": str, "dry_run": bool, "status": str, "fingerprint": str,
    "seed": int, "started_utc": str, "wall_seconds": (int, float), "provenance": dict,
    "prediction": dict, "config": dict, "workload": dict, "server": dict, "requests": list,
    "samples": dict, "summary": dict, "validity": dict,
}
REQUIRED_PROVENANCE = ("git_commit", "git_dirty", "timestamp_utc", "hostname",
                       "python_version", "versions", "seed", "command")
REQUIRED_REQUEST = ("request_id", "kind", "phase", "outcome", "ttft_ms", "e2e_ms",
                    "output_tokens", "prompt_tokens", "completion_tokens", "cached_tokens",
                    "server_mm", "status_code", "error", "tags")
REQUIRED_SERVER = ("version", "launch", "metrics_before", "metrics_after", "counters")


def validate_artifact(d: Any) -> list[str]:
    """Problems that make a point file unusable. An empty list means it is valid."""
    if not isinstance(d, dict):
        return ["artifact is not a JSON object"]
    errs: list[str] = []
    for key, typ in REQUIRED_TOP.items():
        if key not in d:
            errs.append(f"missing key {key!r}")
        elif not isinstance(d[key], typ) or (typ is int and isinstance(d[key], bool)):
            errs.append(f"{key!r} has type {type(d[key]).__name__}")
    if errs:
        return errs
    if d["schema_version"] != SCHEMA_VERSION or d["kind"] != ARTIFACT_KIND:
        errs.append(f"not a {ARTIFACT_KIND} v{SCHEMA_VERSION} file")
    if d["experiment"] not in EXPERIMENTS:
        errs.append(f"unknown experiment {d['experiment']!r}")
    if d["mode"] not in MODES:
        errs.append(f"unknown mode {d['mode']!r}")
    if d["arm"] not in xe.MM_ARMS:
        errs.append(f"unknown arm {d['arm']!r}")
    if d["status"] not in ("complete", "failed"):
        errs.append(f"unknown status {d['status']!r}")
    for key in REQUIRED_PROVENANCE:
        if key not in d["provenance"]:
            errs.append(f"provenance missing {key!r}")
    for key in REQUIRED_SERVER:
        if key not in d["server"]:
            errs.append(f"server missing {key!r}")
    for key in ("point", "group", "server_env_requested", "loadgen", "images_synthetic"):
        if key not in d["config"]:
            errs.append(f"config missing {key!r}")
    for key in ("requested", "realized"):
        if key not in d["workload"]:
            errs.append(f"workload missing {key!r}")
    if not isinstance(d["validity"].get("valid"), bool) or not isinstance(
            d["validity"].get("reasons"), list):
        errs.append("validity must be {valid: bool, reasons: list}")
    if d["dry_run"] and d["validity"].get("valid"):
        errs.append("a dry run must never be marked valid")
    if "all" not in d["summary"]:
        errs.append("summary missing 'all'")
    for i, rec in enumerate(d["requests"]):
        missing = [k for k in REQUIRED_REQUEST if k not in rec]
        if missing:
            errs.append(f"requests[{i}] missing {missing}")
            break
        if rec["outcome"] not in Outcome.ALL:
            errs.append(f"requests[{i}] has unknown outcome {rec['outcome']!r}")
            break
    if d["mode"] == "open_loop" and not isinstance(d.get("loadgen"), dict):
        errs.append("an open_loop point needs the 'loadgen' section")
    return errs


def _version(pkg: str) -> str | None:
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return None


def capture_provenance(seed: int, argv: list[str]) -> dict[str, Any]:
    prov = Provenance.capture(repo_root=REPO_ROOT, seed=seed)
    d = asdict(prov)
    d["git_commit"] = prov.repo_sha
    d["git_dirty"] = prov.repo_dirty
    d["command"] = ["bench/run_vlm.py", *argv]
    d["versions"] = {
        "python": prov.python_version, "torch": prov.torch_version,
        **{p: _version(p) for p in ("httpx", "numpy", "pillow", "tokenizers",
                                    "transformers", "vllm", "flashinfer-python")},
    }
    return d


_PREDICTIONS: dict[str, Any] | None = None


def prediction_for(experiment: str) -> dict[str, Any]:
    """The experiment's row of docs/vlm/PREDICTIONS.md, with the file's hash."""
    global _PREDICTIONS
    if _PREDICTIONS is None:
        rows: dict[str, str] = {}
        sha = commit = None
        if PREDICTIONS_PATH.exists():
            raw = PREDICTIONS_PATH.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            for line in raw.decode().splitlines():
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                if len(cells) == 3 and cells[0] in EXPERIMENTS:
                    rows[cells[0]] = cells[2]
            from serving.metrics.artifact import _run

            commit = _run(["git", "log", "-1", "--format=%H", "--", str(PREDICTIONS_PATH)],
                          cwd=str(REPO_ROOT))
        _PREDICTIONS = {"rows": rows, "sha256": sha, "commit": commit}
    return {
        "text": _PREDICTIONS["rows"].get(experiment),
        "file": "docs/vlm/PREDICTIONS.md",
        "file_sha256": _PREDICTIONS["sha256"],
        "file_last_commit": _PREDICTIONS["commit"] or None,
    }


def point_path(out: Path, experiment: str, tag: str, arm: str, label: str) -> Path:
    return out / experiment / tag / arm / f"{label}.json"


def write_json_atomic(path: Path, obj: dict[str, Any]) -> None:
    """Write through a temporary file, so a killed job never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True))
    os.replace(tmp, path)


def already_done(path: Path, fingerprint: str) -> bool:
    """True when `path` holds a complete, valid artifact of this exact point."""
    try:
        d = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return (not validate_artifact(d) and d["status"] == "complete"
            and d["fingerprint"] == fingerprint)


def fresh_images_needed(point: Point) -> int:
    """Upper bound on distinct manifest images a point draws (for the offsets)."""
    wl = point.workload
    if wl is None or point.mode == "legibility" or wl.image_fraction == 0:
        return 0
    if wl.repeat_mode == "zipf":
        return wl.popular_set
    n = wl.n_requests
    if point.mode == "open_loop":
        n = int((point.warmup_s + point.duration_s + point.drain_s) * (point.rate_rps or 1) * 1.5)
    return max(1, int(n / wl.turns * wl.image_fraction * wl.images_per_request) + 1)


# ---------------------------------------------------------------------------
# Servers: stub, launched, external
# ---------------------------------------------------------------------------


def _sync_scraper(adapter: xe.EngineAdapter, base_url: str) -> Any:
    return lambda: adapter.scrape_counters(base_url)


def _port_in_use(host: str, port: int) -> bool:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1.0)
        return sock.connect_ex((host, port)) == 0


class Launcher:
    """Starts and stops the server for one group. Subclasses: stub, real, external."""

    def __init__(self, args: argparse.Namespace, arm: xe.ArmSpec) -> None:
        self.args = args
        self.arm = arm
        self.adapter = xe.adapter_for(arm.engine, **(
            {"python": args.server_python} if args.server_python else {}))
        self.adapter.model_name = xe.MM_SERVED_MODEL_NAME
        self.proc: xe.ServerProcess | None = None
        self.client: httpx.AsyncClient | None = None

    def start(self, group: str, env: dict[str, str], log_dir: Path) -> Target:
        raise NotImplementedError

    def require_alive(self, when: str) -> None:
        """Raise unless the server this launcher started is still running. A
        launcher with no process of its own (stub, external) has nothing to check."""
        if self.proc is not None and not self.proc.alive():
            raise xe.ServerStartError(
                f"our server process is not running {when} (exit code "
                f"{self.proc.proc.returncode}); answers on this port came from something "
                f"else. Log {self.proc.log_path}:\n{self.proc.log_tail()}")

    async def stop(self) -> None:
        if self.client is not None:
            await self.client.aclose()
            self.client = None
        if self.proc is not None:
            self.proc.stop()
            self.proc = None


class StubLauncher(Launcher):
    def start(self, group: str, env: dict[str, str], log_dir: Path) -> Target:
        stub = StubServer(env if self.arm.engine == "ours" else {}, flavor=self.arm.engine)
        self.stub = stub
        self.client = httpx.AsyncClient(transport=stub.transport())
        return Target(
            chat_url="http://stub/v1/chat/completions", model=xe.MM_SERVED_MODEL_NAME,
            client=self.client, scrape=stub.metrics,
            normalize=xe.OursAdapter(probe_backend=False, python="stub").server_counters,
            launch={"kind": "stub", "group": group, "env": env}, server_version="stub",
        )


class ProcessLauncher(Launcher):
    def start(self, group: str, env: dict[str, str], log_dir: Path) -> Target:
        a = self.args
        # The group's knobs are appended to the arm's own environment, so the
        # adapter's recorded flags (prefix cache on or off) describe this launch.
        applied = dict(env) if self.arm.engine == "ours" else {}
        arm = replace(self.arm, env=self.arm.env + tuple(applied.items()))
        spec = self.adapter.launch_spec(arm, a.weights, host="127.0.0.1", port=a.port)
        base = xe.base_url_for("127.0.0.1", a.port)
        log_path = log_dir / f"server_{group}.log"
        # Something already listening on our port would answer the health check
        # for a server of ours that failed to bind, and every request would then
        # go to someone else's server (FINDINGS V-029: two jobs on one node).
        if _port_in_use("127.0.0.1", a.port):
            raise xe.ServerStartError(
                f"port {a.port} on this node is already in use before our server started; "
                "another job's server would answer for ours. Pass a different --port")
        self.proc = xe.ServerProcess(spec, log_path, self.adapter.health_url(base)).start()
        healthy_s = self.proc.wait_healthy(timeout_s=a.startup_timeout)
        time.sleep(2.0)
        self.require_alive("right after the health check passed")
        self.client = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=None),
            timeout=a.timeout)
        log_text = log_path.read_text(errors="replace")
        return Target(
            chat_url=self.adapter.chat_url(base), model=xe.MM_SERVED_MODEL_NAME,
            client=self.client, scrape=_sync_scraper(self.adapter, base),
            normalize=self.adapter.server_counters,
            launch={"kind": "process", "group": group, **spec.as_dict(),
                    "env_applied": applied, "healthy_after_s": healthy_s,
                    "log": str(log_path),
                    "attention_backend": self.adapter.detect_attention_backend(log_text),
                    "resolved_defaults": self.adapter.resolved_defaults(log_text)},
            server_version=self.adapter.query_version(base),
        )


class ExternalLauncher(Launcher):
    """A server someone else started (`--url`). Its configuration is taken on trust."""

    def start(self, group: str, env: dict[str, str], log_dir: Path) -> Target:
        base = dc.base_url_of(self.args.url)
        self.client = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=None),
            timeout=self.args.timeout)
        return Target(
            chat_url=self.adapter.chat_url(base), model=xe.MM_SERVED_MODEL_NAME,
            client=self.client, scrape=_sync_scraper(self.adapter, base),
            normalize=self.adapter.server_counters,
            launch={"kind": "external", "group": group, "url": base,
                    "env_note": "server_env_requested was NOT applied by this driver; the "
                                "server was already running"},
            server_version=self.adapter.query_version(base),
        )


async def warm_up(target: Target, timeout_s: float) -> list[dict[str, Any]]:
    """
    Two text requests and one image request before the first point of a group,
    so the first measured request does not pay one-time start-up costs. The
    image is a generated grey PNG that is in no manifest, so it can never be
    the same image as a measured one.
    """
    cfg = LoadGenConfig(url=target.chat_url, model=target.model, request_timeout_s=timeout_s,
                        extra_body={"stream_options": {"include_usage": True}})
    url = image_data_url(synthetic_png(640, 480, -1))
    specs = [
        RequestSpec(0, 0.0, "warm up one", 8),
        RequestSpec(1, 0.0, "warm up two", 8),
        RequestSpec(2, 0.0, "warm up", 8,
                    messages=build_image_messages("Describe this image.", [url]),
                    tags={"kind": "warmup"}),
    ]
    results = await _run_probe(specs, cfg, target.client)
    return [{"outcome": r.outcome, "ttft_ms": r.ttft_ms, "error": r.error} for r in results]


# ---------------------------------------------------------------------------
# Running an experiment
# ---------------------------------------------------------------------------


async def run_experiment(name: str, args: argparse.Namespace, manifest: dict[str, Any],
                         provenance: dict[str, Any], deadline: float | None) -> int:
    arm_id = ENGINE_ARMS[args.engine]
    arm = xe.get_mm_arm(arm_id)
    exp = build_experiment(name, rates=args.rates)
    tag = DRY_RUN_TAG if args.dry_run else args.tag
    out = Path(args.out)
    source = ImageSource(args.images, synthetic=args.dry_run or args.synthetic_images)
    tokenizer = None if args.dry_run else load_tokenizer(args.weights)

    points = [p for p in exp.points if args.engine in p.engines]
    if args.points:
        unknown = set(args.points) - {p.label for p in points}
        if unknown:
            raise SystemExit(f"{name}: unknown point(s) {sorted(unknown)} for engine "
                             f"{args.engine}; try --list")
        points = [p for p in points if p.label in args.points]
    if args.dry_run:
        points = [shrink_for_dry_run(p) for p in points]

    # Each point starts where the previous one's images end, so no point's
    # images are warm in a cache because an earlier point sent them.
    offsets: dict[str, int] = {}
    cursor = 0
    for p in exp.points:
        offsets[p.label] = cursor % len(manifest["images"])
        cursor += fresh_images_needed(p)

    # vLLM has none of our launch knobs: one server serves every point.
    group_of = (lambda p: p.group) if arm.engine == "ours" else (lambda p: "default")
    groups: list[str] = []
    for p in points:
        if group_of(p) not in groups:
            groups.append(group_of(p))
    if args.url and len(groups) > 1 and not args.group:
        raise SystemExit(f"{name} needs {len(groups)} server configurations {groups}; "
                         "with --url pick one with --group")
    if args.group:
        groups = [g for g in groups if g == args.group]

    index: list[dict[str, Any]] = []
    failed = incomplete = False
    launcher_cls = (StubLauncher if args.dry_run else
                    ExternalLauncher if args.url else ProcessLauncher)

    for group in groups:
        todo = []
        for p in (p for p in points if group_of(p) == group):
            path = point_path(out, name, tag, arm_id, p.label)
            fp = point_fingerprint(p, args.seed, arm_id, args.dry_run)
            if not args.force and already_done(path, fp):
                index.append({"point": p.label, "status": "skipped (already complete)",
                              "file": path.name})
                print(f"  [{name}/{p.label}] already complete, skipping")
            else:
                todo.append((p, path))
        if not todo:
            continue
        if deadline is not None and time.monotonic() + todo[0][0].estimate_s() > deadline:
            incomplete = True
            index += [{"point": p.label, "status": "not run (time budget)"} for p, _ in todo]
            continue

        env = exp.groups.get(group, {}) if arm.engine == "ours" else {}
        launcher = launcher_cls(args, arm)
        print(f"[{name}] group {group}: starting server ({launcher_cls.__name__}) env={env}")
        try:
            target = launcher.start(group, env, out / name / tag / arm_id / "_logs")
            target.launch["warmup"] = await warm_up(target, args.timeout)
            saturated: set[str] = set()
            for p, path in todo:
                if p.series and p.series in saturated:
                    index.append({"point": p.label,
                                  "status": "skipped (a lower rate of this series saturated)"})
                    print(f"  [{name}/{p.label}] skipped: series {p.series} already saturated")
                    continue
                if deadline is not None and time.monotonic() + p.estimate_s() > deadline:
                    incomplete = True
                    index.append({"point": p.label, "status": "not run (time budget)"})
                    continue
                print(f"  [{name}/{p.label}] {p.mode} ...", flush=True)
                art = await run_point(
                    p, target, experiment=exp, arm=arm_id, seed=args.seed, manifest=manifest,
                    source=source, image_offset=offsets[p.label], dry_run=args.dry_run,
                    provenance=provenance, group_env=env, tokenizer=tokenizer,
                    slo=(args.slo_ttft_ms, args.slo_tpot_ms), timeout_s=args.timeout,
                )
                launcher.require_alive(f"after point {p.label}; that point was not written")
                died = replica_died(art)
                if died:
                    # The HTTP process is up but its engine stopped: every later
                    # request would get HTTP 503 and look like saturation
                    # (docs/vlm/FINDINGS.md V-036). Say so in the artifact.
                    art["validity"]["valid"] = False
                    art["validity"]["reasons"].insert(
                        0, f"SERVER ENGINE DIED during this point: {died}")
                problems = validate_artifact(art)
                if problems:
                    raise RuntimeError(f"{p.label}: artifact failed its own schema: {problems}")
                write_json_atomic(path, art)
                frac = art["summary"]["steady_completed_fraction"]
                ttft = art["summary"]["all"]["ttft_ms"].get("p50")
                print(f"  [{name}/{p.label}] {art['status']}: "
                      f"{art['summary']['requests_completed']}/{art['summary']['requests_total']}"
                      f" completed, ttft p50 {dc.fmt_num(ttft)} ms -> {path}")
                index.append({"point": p.label, "status": art["status"],
                              "file": path.name, "valid": art["validity"]["valid"]})
                failed |= art["status"] != "complete"
                if p.series and not args.dry_run and frac is not None and frac < 0.5:
                    saturated.add(p.series)
                if died:
                    failed = True
                    if p.series:
                        saturated.add(p.series)
                    print(f"  [{name}/{p.label}] SERVER ENGINE DIED ({died}); restarting the "
                          "server for the remaining points", file=sys.stderr, flush=True)
                    await launcher.stop()
                    target = launcher.start(group, env, out / name / tag / arm_id / "_logs")
                    target.launch["warmup"] = await warm_up(target, args.timeout)
        except xe.ServerStartError as exc:
            failed = True
            index.append({"group": group, "status": f"server did not start: {exc}"[:2000]})
            print(f"[{name}] group {group}: SERVER DID NOT START\n{exc}", file=sys.stderr)
        finally:
            await launcher.stop()

    write_json_atomic(out / name / tag / arm_id / "index.json", {
        "experiment": name, "arm": arm_id, "tag": tag, "dry_run": args.dry_run,
        "seed": args.seed, "git_commit": provenance["git_commit"],
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "points": index,
    })
    return EXIT_FAILED if failed else EXIT_INCOMPLETE if incomplete else EXIT_OK


def replica_died(art: dict[str, Any]) -> str | None:
    """The server's own words if any request was refused because the engine had
    stopped (our server answers HTTP 503 "replica stopped: <error>"), else None."""
    for r in art.get("requests", ()):
        err = r.get("error") or ""
        if "replica stopped" in err or "replica_unavailable" in err:
            at = err.find("replica stopped")
            return err[at if at >= 0 else 0:][:200]
    return None


def list_points(names: list[str], args: argparse.Namespace) -> str:
    rows = []
    for name in names:
        exp = build_experiment(name, rates=args.rates)
        for p in exp.points:
            rows.append([name, p.label, p.group, p.mode, ",".join(p.engines),
                         f"{p.rate_rps:g}" if p.rate_rps else "-",
                         json.dumps(p.params, sort_keys=True)[:70]])
    return dc.render_table(["exp", "point", "group", "mode", "engines", "rate", "params"], rows)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run image-serving experiments E1-E6 against one engine.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("experiment", help="E1..E6, a comma-separated list, or 'all'")
    p.add_argument("--engine", choices=sorted(ENGINE_ARMS), default="ours")
    p.add_argument("--dry-run", action="store_true",
                   help="use the in-process stub server and generated images; no GPU")
    p.add_argument("--out", default=str(DEFAULT_OUT), help="results root")
    p.add_argument("--tag", default="local",
                   help="directory under the experiment, normally the GPU name")
    p.add_argument("--weights", default=os.environ.get("LLM_WEIGHTS_PATH"),
                   help="model directory (real runs)")
    p.add_argument("--images", default=None, help="COCO val2017 directory (real runs)")
    p.add_argument("--synthetic-images", action="store_true",
                   help="send generated PNGs to a REAL server (plumbing checks only)")
    p.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--points", type=lambda s: [x for x in s.split(",") if x], default=None,
                   help="only these point labels")
    p.add_argument("--rates", type=lambda s: tuple(float(x) for x in s.split(",") if x),
                   default=None, help="override every open-loop rate list (requests/s)")
    p.add_argument("--port", type=int, default=8021)
    p.add_argument("--url", default=None,
                   help="use an already-running server instead of launching one")
    p.add_argument("--group", default=None, help="only this server configuration")
    p.add_argument("--server-python", default=None,
                   help="interpreter that launches the server (default: $XENGINE_SERVER_PY "
                        "or this one)")
    p.add_argument("--startup-timeout", type=float, default=900.0)
    p.add_argument("--timeout", type=float, default=120.0, help="per-request timeout, s")
    p.add_argument("--slo-ttft-ms", type=float, default=2000.0)
    p.add_argument("--slo-tpot-ms", type=float, default=100.0)
    p.add_argument("--time-budget-s", type=float, default=None,
                   help="do not START a point that would end after this many seconds; "
                        f"exit {EXIT_INCOMPLETE} if any were left")
    p.add_argument("--force", action="store_true", help="rerun points that are already complete")
    p.add_argument("--list", action="store_true", help="print the points and exit")
    return p


def _raise_on_sigterm(signum: int, frame: Any) -> None:
    # Slurm sends SIGTERM before it stops a job. Turning it into an exception
    # lets the `finally` blocks stop the server instead of orphaning it.
    raise SystemExit(128 + signum)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    names = (list(EXPERIMENTS) if args.experiment.lower() == "all"
             else [x.strip().upper() for x in args.experiment.split(",") if x.strip()])
    for n in names:
        if n not in EXPERIMENTS:
            raise SystemExit(f"unknown experiment {n!r}; expected one of {EXPERIMENTS} or 'all'")
    if args.list:
        print(list_points(names, args))
        return EXIT_OK
    if not args.dry_run and not args.url and not args.weights:
        raise SystemExit("a real run needs --weights (or LLM_WEIGHTS_PATH), or --url, "
                         "or --dry-run")
    if not args.dry_run and not args.images and not args.synthetic_images:
        raise SystemExit("a real run needs --images (COCO val2017), or --synthetic-images")

    manifest = json.loads(Path(args.manifest).read_text())
    provenance = capture_provenance(args.seed, argv)
    deadline = time.monotonic() + args.time_budget_s if args.time_budget_s else None
    if not args.dry_run:
        signal.signal(signal.SIGTERM, _raise_on_sigterm)

    rc = EXIT_OK
    for name in names:
        one = asyncio.run(run_experiment(name, args, manifest, provenance, deadline))
        rc = EXIT_FAILED if EXIT_FAILED in (rc, one) else max(rc, one)
    print(f"run_vlm: {','.join(names)} engine={args.engine} "
          f"{'dry-run ' if args.dry_run else ''}exit={rc}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
