"""
Fit the mock replica's step-time model to a real replica, then measure the gap.

The mock (serving/fleet/mock_replica.py) models one scheduler step as

    step_ms = base_ms + per_seq_ms * n_decoding + prefill_ms_per_token * prefill_tokens

Its decode terms came from GPU measurements; its prefill coefficient was a
placeholder. This script measures both on an unloaded server, one request at a
time, so queueing never enters:

    TTFT(L)  ~ a + b * L      (L = prompt tokens; b is prefill_ms_per_token)
    TPOT     ~ base_ms + per_seq_ms   (batch 1)

Every prompt is fresh random text, so no request hits the prefix cache. The
server's own token count for a length is learned from a sibling request of the
same length (non-streaming, max_tokens=1), because our server reports usage
only on non-streaming responses.

    python scripts/fit_mock.py measure --url http://127.0.0.1:8000 --out real.json
    python scripts/fit_mock.py fit real.json                 # prints MOCK_* values
    python scripts/fit_mock.py compare real.json mock.json   # mock-vs-real gap

Each side is fitted in ITS OWN tokens. The mock counts 4 characters per token
(about right for English with the Llama 3 tokenizer); the Greek-letter words
used here are ~7 characters per real token. `compare` therefore compares the
two lines at equal token counts, not at equal text.

The mock stays a mechanics tool: this fit makes its timing plausible, it does
not make it a source of performance numbers.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import httpx

WORDS = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi "
         "omicron pi rho sigma tau upsilon phi chi psi omega").split()


def text_of(rng: random.Random, n_words: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(n_words))


def prompt_tokens(client: httpx.Client, url: str, rng: random.Random, n_words: int) -> int:
    r = client.post(url, json={"messages": [{"role": "user", "content": text_of(rng, n_words)}],
                               "max_tokens": 1, "stream": False})
    r.raise_for_status()
    return int(r.json()["usage"]["prompt_tokens"])


def timed_stream(client: httpx.Client, url: str, text: str, max_tokens: int) -> tuple[float, float]:
    """(ttft_ms, tpot_ms) for one streamed request."""
    t0 = time.perf_counter()
    times = []
    with client.stream("POST", url, json={"messages": [{"role": "user", "content": text}],
                                          "max_tokens": max_tokens, "ignore_eos": True,
                                          "stream": True}) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data:") or line.strip() == "data: [DONE]":
                continue
            try:
                ch = json.loads(line[5:])["choices"][0]
            except (ValueError, KeyError, IndexError):
                continue
            if (ch.get("delta") or {}).get("content"):
                times.append(time.perf_counter() - t0)
    if len(times) < 2:
        raise RuntimeError(f"stream produced {len(times)} tokens")
    return 1e3 * times[0], 1e3 * (times[-1] - times[0]) / (len(times) - 1)


def measure(args) -> dict:
    url = args.url.rstrip("/") + "/v1/chat/completions"
    rng = random.Random(args.seed)
    rows = []
    with httpx.Client(timeout=300) as c:
        timed_stream(c, url, text_of(rng, 64), 8)            # warm-up, discarded
        for n_words in args.words:
            tokens = prompt_tokens(c, url, rng, n_words)
            for rep in range(args.reps):
                ttft, tpot = timed_stream(c, url, text_of(rng, n_words), args.output_tokens)
                rows.append({"words": n_words, "prompt_tokens": tokens, "rep": rep,
                             "ttft_ms": ttft, "tpot_ms": tpot})
                print(f"words={n_words} tokens={tokens} ttft={ttft:.1f}ms tpot={tpot:.2f}ms",
                      flush=True)
    out = {"url": args.url, "label": args.label, "seed": args.seed,
           "output_tokens": args.output_tokens, "rows": rows}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=1))
    return out


def linfit(xs: list[float], ys: list[float]) -> tuple[float, float, float]:
    """Least squares y = a + b x; returns (a, b, r2)."""
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        raise ValueError("need at least two distinct x values")
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sxx
    a = my - b * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys, strict=True))
    return a, b, (1 - ss_res / ss_tot) if ss_tot else 1.0


def fit(data: dict) -> dict:
    rows = data["rows"]
    a, b, r2 = linfit([r["prompt_tokens"] for r in rows], [r["ttft_ms"] for r in rows])
    tpot = statistics.median(r["tpot_ms"] for r in rows)
    return {
        "ttft_intercept_ms": a,
        "prefill_ms_per_token": b,
        "ttft_r2": r2,
        "tpot_batch1_ms_median": tpot,
        "n": len(rows),
        "env": {"MOCK_PREFILL_MS_PER_TOKEN": round(b, 6)},
        "note": ("Only the prefill coefficient is taken from this fit. base_ms and "
                 "per_seq_ms need a batch sweep (results/p05_cuda_graph); at batch 1 "
                 "their sum should match tpot_batch1_ms_median."),
    }


def compare(real: dict, mock: dict) -> dict:
    fr, fm = fit(real), fit(mock)
    lengths = sorted({r["prompt_tokens"] for r in real["rows"]})
    pts = []
    for L in lengths:
        tr = fr["ttft_intercept_ms"] + fr["prefill_ms_per_token"] * L
        tm = fm["ttft_intercept_ms"] + fm["prefill_ms_per_token"] * L
        pts.append({"prompt_tokens": L, "real_ttft_ms": tr, "mock_ttft_ms": tm,
                    "gap_pct": 100 * (tm - tr) / tr if tr else None})
    return {"real": fr, "mock": fm, "ttft_by_length": pts,
            "tpot_gap_pct": 100 * (fm["tpot_batch1_ms_median"] - fr["tpot_batch1_ms_median"])
            / fr["tpot_batch1_ms_median"]}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--url", required=True)
    m.add_argument("--label", default="real")
    m.add_argument("--words", type=lambda s: [int(x) for x in s.split(",")],
                   # 6000 words ~ 7,100 tokens, under the server's 8,192-token cap
                   default=[128, 512, 1024, 2048, 4096, 6000])
    m.add_argument("--reps", type=int, default=5)
    m.add_argument("--output-tokens", type=int, default=33)
    m.add_argument("--seed", type=int, default=20261214)
    m.add_argument("--out")
    f = sub.add_parser("fit")
    f.add_argument("data")
    c = sub.add_parser("compare")
    c.add_argument("real")
    c.add_argument("mock")
    c.add_argument("--out")
    a = p.parse_args(argv)
    if a.cmd == "measure":
        measure(a)
    elif a.cmd == "fit":
        print(json.dumps(fit(json.loads(Path(a.data).read_text())), indent=1))
    else:
        res = compare(json.loads(Path(a.real).read_text()), json.loads(Path(a.mock).read_text()))
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
