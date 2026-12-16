"""
Draw the README charts from the committed artifacts. Standard library only.

    python scripts/make_figures.py

Every bar is read from a JSON file under results/; nothing is typed in by hand.
Writes light and dark SVGs to docs/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
THEMES = {
    "light": {"bg": "#ffffff", "ink": "#191919", "muted": "#666666", "axis": "#d9d9d9",
              "a": "#257de0", "b": "#f47230"},
    "dark": {"bg": "#191919", "ink": "#efefef", "muted": "#9c9c9c", "axis": "#444444",
             "a": "#338ced", "b": "#e76624"},
}
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
W, LEFT, RIGHT, BAR = 760, 230, 80, 18


def load(pattern: str) -> dict:
    """The one artifact matching `pattern`; more or fewer is an error."""
    hits = sorted((ROOT / "results").glob(pattern))
    if len(hits) != 1:
        raise SystemExit(f"{pattern}: expected 1 artifact, found {len(hits)}")
    return json.loads(hits[0].read_text())


def bar_chart(title, subtitle, rows, xmax, legend, theme) -> str:
    """rows: (label, value, text, series 'a'|'b', starts_group)."""
    t = THEMES[theme]
    parts, y = [], 84 + (24 if legend else 0)
    for label, value, text, series, group in rows:
        y += 14 if group else 0
        w = max(value / xmax * (W - LEFT - RIGHT), 1)
        r = min(4, w / 2)
        mid = y + BAR / 2 + 4.5
        parts.append(
            f'<text x="{LEFT - 12}" y="{mid}" text-anchor="end" fill="{t["ink"]}">{label}</text>'
            f'<path d="M{LEFT} {y}h{w - r:.1f}q{r} 0 {r} {r}v{BAR - 2 * r}q0 {r} -{r} {r}'
            f'H{LEFT}z" fill="{t[series]}"/>'
            f'<text x="{LEFT + w + 8:.1f}" y="{mid}" fill="{t["ink"]}" '
            f'font-weight="600">{text}</text>')
        y += BAR + 10
    top = 78 + (24 if legend else 0)
    key, x = "", 24
    for series, name in legend:
        key += (f'<rect x="{x}" y="76" width="12" height="12" rx="3" fill="{t[series]}"/>'
                f'<text x="{x + 18}" y="86.5" fill="{t["muted"]}">{name}</text>')
        x += 40 + 7 * len(name)
    h = y + 12
    alt = "; ".join(f"{label}: {text}" for label, _, text, _, _ in rows)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" '
            f'height="{h}" font-family="{FONT}" font-size="13" role="img">'
            f"<title>{title}. {alt}</title>"
            f'<rect width="{W}" height="{h}" rx="8" fill="{t["bg"]}"/>'
            f'<text x="24" y="34" font-size="17" font-weight="600" fill="{t["ink"]}">{title}</text>'
            f'<text x="24" y="56" fill="{t["muted"]}">{subtitle}</text>{key}'
            f'<line x1="{LEFT}" y1="{top}" x2="{LEFT}" y2="{y - 4}" stroke="{t["axis"]}"/>'
            + "".join(parts) + "</svg>\n")


def agent():
    names = [("Ours: drop KV", "agent_drop_cg", "a"), ("Ours: pin 5 s", "agent_pin5_cg", "a"),
             ("Ours: offload to host", "agent_offload_cg", "a"),
             ("Ours: adaptive", "agent_adaptive_cg", "a"),
             ("SGLang 0.5.21", "xengine/agent_sglang", "b"),
             ("vLLM 0.31", "xengine/agent_vllm", "b")]
    rows = []
    for label, stem, series in names:
        d = load(f"p3_agent/NVIDIA_H200/{stem}_medium_n24.json")
        ok, n = d["sessions_meeting_slo"], d["sessions_completed"]
        rows.append((label, ok, f"{ok} of {n}", series, stem == "xengine/agent_sglang"))
    return ("Agent sessions finished with every reply starting within 1 s",
            "Llama 3.1 8B on one H200, 24 agents, 2 s median tool waits, KV cache capped",
            rows, 140, [("a", "This system, by KV policy"), ("b", "Reference engines")])


def routing():
    names = [("Bounded-load hash", "bounded_load_hash"), ("Consistent hash", "consistent_hash"),
             ("Least outstanding", "least_outstanding"),
             ("Greedy prefix affinity", "prefix_aware"), ("Load-scored", "load_scored")]
    rows = []
    for label, p in names:
        d = load(f"p2_fleet/routing/NVIDIA_L40S_x4_slots0123/run_17180155/*_ws_1_{p}_load48.json")
        v = 100 * d["scalars"]["slo_attainment"]
        rows.append((label, v, f"{v:.0f}%", "a", False))
    return ("Requests served within target, by routing policy",
            "Four 1B replicas on four L40S GPUs, 48 requests/s, shared prefixes fit one cache",
            rows, 100, [])


def engines():
    rows = []
    for label, arm, series in (("Ours, before graphs", "ours", "a"),
                               ("Ours, CUDA graphs", "ours-graphs", "a"),
                               ("vLLM 0.31", "vllm", "b"), ("SGLang 0.5.21", "sglang", "b")):
        reps = [load(f"xengine_graphs/W1/{arm}/concurrency1_rep{r}.json") for r in (1, 2, 3)]
        v = sum(d["metrics"]["output_tok_s"] for d in reps) / 3
        rows.append((label, v, f"{v:.0f}", series, arm == "vllm"))
    return ("Output tokens per second, one request at a time",
            "Llama 3.2 1B on one H200, mean of 3 runs; higher is better",
            rows, 800, [("a", "This system"), ("b", "Reference engines")])


def graphs():
    rows = []
    for gpu in ("H200", "L40S"):
        d = load(f"p05_cuda_graph/cuda_graph_Llama-3.1-8B-Instruct_NVIDIA_{gpu}.json")
        s = next(x for x in d["speed"] if x["batch"] == 1)
        for name, key, series in (("eager", "eager_step_ms", "b"),
                                  ("CUDA graph", "graph_step_ms", "a")):
            rows.append((f"{gpu}, {name}", s[key], f"{s[key]:.1f} ms", series,
                         gpu == "L40S" and name == "eager"))
    return ("Time to generate one token, before and after CUDA graphs",
            "Llama 3.1 8B, batch 1, 1,024-token context; lower is better",
            rows, 26, [("b", "Eager PyTorch"), ("a", "CUDA graph")])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("agent_sessions", agent), ("routing_saturation", routing),
                     ("cuda_graphs", graphs), ("engine_throughput", engines)):
        spec = fn()
        for theme in THEMES:
            (OUT / f"{name}_{theme}.svg").write_text(bar_chart(*spec, theme))
        print(name, [(r[0], r[2]) for r in spec[2]])


if __name__ == "__main__":
    main()
