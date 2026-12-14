"""
Phase 3 benchmark: agent sessions with tool waits.

An agent session is a loop. Each turn sends the WHOLE history (system prompt,
task, every earlier assistant reply and tool result), streams a reply, then
waits for a simulated tool and appends its result. The question is what the
server does with the session's KV during that wait, so the metric that matters
is RESUME TTFT: time to first token of a turn that follows a tool wait. It is
the turn where retained KV either saves a full re-prefill or does not.

Closed loop: N concurrent agents, each running sessions back to back for the
measurement window. N sets memory pressure directly (N sessions x their
growing contexts vs the KV pool), which is the axis the retention policies
trade along.

Defaults (justify before reusing them elsewhere):
- tool results: lognormal, median 600 tokens, clipped to [200, 4000]. Tool
  outputs (file reads, search results, test logs) are the bulk of an agent's
  context growth; the 200-4,000 range is the plan's (§6.2).
- tool waits by regime, lognormal with sigma 1.0 (heavy-tailed):
    fast    median 0.1 s   (in-process tools, cache lookups)
    medium  median 2 s     (web search, small test runs)
    slow    median 20 s    (builds, long test suites, sub-agents)
- turns per session: uniform 4..10; reply length 64 tokens (ignore_eos), so
  output length does not vary between arms.

    python -m bench.run_agent --url http://127.0.0.1:8000 --label pin5 \\
        --regime medium --agents 16 --duration 180 --out results/p3_agent/H200
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx

REGIMES = {"fast": 0.1, "medium": 2.0, "slow": 20.0}
# Measured from job 17082777: prompts of ~35,500 chars hit the 8,192-token cap,
# about 4.3 chars per token; a generated word is ~1.5 tokens, so ~6.5 chars.
CHARS_PER_WORD = 7
WORDS = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi "
         "omicron pi rho sigma tau upsilon phi chi psi omega").split()


def words(rng: random.Random, n_tokens: int) -> str:
    # ~1 token per word for these lowercase Greek-letter words with the Llama 3
    # tokenizer (each is a single token with its leading space).
    return " ".join(rng.choice(WORDS) for _ in range(n_tokens))


@dataclass
class TurnRecord:
    session: str
    turn: int
    sent_at: float
    ttft_s: float | None
    e2e_s: float | None
    prompt_chars: int
    after_wait_s: float
    ok: bool


@dataclass
class SessionRecord:
    session: str
    turns: int
    started: float
    finished: float | None = None
    llm_seconds: float = 0.0
    ok: bool = True
    ended_by_context: bool = False


@dataclass
class Collector:
    turns: list[TurnRecord] = field(default_factory=list)
    sessions: list[SessionRecord] = field(default_factory=list)
    truncated_results: int = 0


async def run_turn(client, url, messages, session_id, returns, tool, max_tokens, timeout,
                   model=None, hints=True):
    body = {"messages": messages, "max_tokens": max_tokens, "ignore_eos": True,
            "stream": True}
    if hints:
        # Our server's retention policies read these. Other engines get the
        # same trace without them (--no-session-hints): their only lever is
        # prefix caching, which is the reference the plan asks for (§6.3).
        body.update(session_id=session_id, session_returns=returns, tool=tool)
    if model:
        body["model"] = model
    t0 = time.monotonic()
    ttft = None
    text = []
    async with client.stream("POST", url, json=body, timeout=timeout) as r:
        if r.status_code != 200:
            await r.aread()
            return None, None, "", False
        finish, failed = None, False
        async for line in r.aiter_lines():
            if not line.startswith("data:"):
                continue
            if line.strip() == "data: [DONE]":
                finish = finish or "done"
                continue
            try:
                obj = json.loads(line[5:])
            except ValueError:
                continue
            if "error" in obj:
                failed = True               # router/proxy error frame: not a completed turn
                continue
            try:
                choice = obj["choices"][0]
            except (KeyError, IndexError):
                continue                    # e.g. vLLM's trailing usage-only chunk
            delta = choice.get("delta") or {}
            if delta.get("content"):
                if ttft is None:
                    ttft = time.monotonic() - t0
                text.append(delta["content"])
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    # A turn counts only if the stream really finished, and not with an error.
    ok = finish is not None and finish != "error" and not failed
    return ttft, time.monotonic() - t0, "".join(text), ok


async def agent(idx, args, url, deadline, col: Collector, rng: random.Random):
    k = 0
    wait_median = REGIMES[args.regime]
    async with httpx.AsyncClient() as client:
        while time.monotonic() < deadline:
            sid = f"{args.label}-{args.regime}-n{args.agents}-a{idx}s{k}"
            k += 1
            n_turns = rng.randint(args.min_turns, args.max_turns)
            messages = [
                {"role": "system", "content": f"[{sid}] " + words(rng, args.system_tokens)},
                {"role": "user", "content": words(rng, args.task_tokens)},
            ]
            rec = SessionRecord(sid, n_turns, time.monotonic())
            col.sessions.append(rec)
            wait = 0.0
            for t in range(n_turns):
                returns = t < n_turns - 1
                result = 0
                if returns:
                    # Plan the tool result BEFORE sending, so session_returns is
                    # truthful. Agents truncate tool output to fit their context
                    # window; one that cannot fit a minimal result ends here.
                    # Without this, long sessions were REJECTED by the server's
                    # prompt cap (job 17082777: 50 of 762 turns), and every arm
                    # silently lost its longest sessions.
                    result = int(min(4000, max(200, rng.lognormvariate(math.log(600), 0.8))))
                    used = sum(len(m["content"]) for m in messages)
                    room = (args.max_context_chars - used
                            - args.output_tokens * CHARS_PER_WORD) // CHARS_PER_WORD
                    if room < 200:
                        returns = False
                        rec.ended_by_context = True
                    elif result > room:
                        result = int(room)
                        col.truncated_results += 1
                sent = time.monotonic()
                try:
                    ttft, e2e, text, ok = await run_turn(
                        client, url, messages, sid, returns, "tool", args.output_tokens,
                        args.timeout, model=getattr(args, "model", None),
                        hints=getattr(args, "session_hints", True))
                except Exception:  # noqa: BLE001 — a failed turn is data
                    ttft, e2e, text, ok = None, None, "", False
                col.turns.append(TurnRecord(sid, t, sent - args.t0, ttft, e2e,
                                            sum(len(m["content"]) for m in messages), wait, ok))
                if not ok:
                    rec.ok = False
                    break
                rec.llm_seconds += e2e or 0.0
                if not returns:
                    break
                wait = rng.lognormvariate(math.log(wait_median), args.wait_sigma)
                await asyncio.sleep(wait)
                messages = messages + [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": "tool result: " + words(rng, result)},
                ]
            rec.finished = time.monotonic()


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, math.ceil(q / 100 * len(xs)) - 1))]


async def server_stats(base: str, replicas: list[str]) -> dict:
    """
    The scheduler block of /health. Behind a router, the router's /health has
    no scheduler, so numeric fields are SUMMED over the replicas instead
    (ratios such as cache_block_hit_rate are left out; recompute them from
    the summed counts).
    """
    async with httpx.AsyncClient() as c:
        if not replicas:
            r = await c.get(f"{base}/health")
            try:
                health = r.json()
            except ValueError:
                health = {}            # vLLM and SGLang answer /health with no JSON body
            return {"scheduler": (health or {}).get("scheduler", {})}
        total: dict = {}
        per = []
        for r in replicas:
            sch = (await c.get(f"{r.rstrip('/')}/health")).json().get("scheduler", {})
            per.append(sch)
            for k, v in sch.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and "rate" not in k:
                    total[k] = total.get(k, 0) + v
        return {"scheduler": total, "per_replica": per}


async def main_async(args):
    base = args.url.rstrip("/")
    url = f"{base}/v1/chat/completions"
    replicas = [r for r in (args.replicas or "").split(",") if r]
    before = await server_stats(base, replicas)
    args.t0 = time.monotonic()
    deadline = args.t0 + args.duration
    col = Collector()
    rng = random.Random(args.seed)
    await asyncio.gather(*(agent(i, args, url, deadline, col, random.Random(rng.random()))
                           for i in range(args.agents)))
    after = await server_stats(base, replicas)

    warm = args.warmup
    resume = [t.ttft_s * 1e3 for t in col.turns
              if t.turn > 0 and t.ok and t.ttft_s is not None and t.sent_at >= warm]
    first = [t.ttft_s * 1e3 for t in col.turns
             if t.turn == 0 and t.ok and t.ttft_s is not None and t.sent_at >= warm]
    done = [s for s in col.sessions if s.finished is not None and s.ok
            and s.started - args.t0 >= warm]
    complete_s = [s.finished - s.started for s in done]
    llm_s = [s.llm_seconds for s in done]
    slo_ok = 0
    by_session: dict[str, list[TurnRecord]] = {}
    for t in col.turns:
        by_session.setdefault(t.session, []).append(t)
    for s in done:
        ts = by_session.get(s.session, [])
        if ts and all(t.ok and t.ttft_s is not None and t.ttft_s * 1e3 <= args.slo_ttft_ms
                      for t in ts):
            slo_ok += 1

    sb, sa = before.get("scheduler", {}), after.get("scheduler", {})

    def delta(key):
        # Counters are cumulative over the server's life, and one server runs
        # several cells, so each cell reports after - before. A RATIO is not a
        # counter: subtracting two ratios is meaningless (job 17099755 printed
        # a negative hit rate), so ratios are dropped here and recomputed below
        # from counter deltas. Dicts of counters are differenced per key.
        a, b = sa.get(key), sb.get(key)
        if "rate" in key:
            return None
        if isinstance(a, dict):
            b = b if isinstance(b, dict) else {}
            return {k: (v - b.get(k, 0)) if isinstance(v, (int, float)) else v
                    for k, v in a.items()}
        return (a - b) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else a

    retention_keys = sorted(k for k in sa if k.startswith("retention_")
                            and "rate" not in k)
    res = {
        "label": args.label, "regime": args.regime, "agents": args.agents,
        "session_hints": getattr(args, "session_hints", True),
        "duration_s": args.duration, "warmup_s": warm,
        "turns_sent": len(col.turns), "turns_failed": sum(not t.ok for t in col.turns),
        "sessions_completed": len(done),
        "sessions_ended_by_context": sum(s.ended_by_context for s in done),
        "tool_results_truncated": col.truncated_results,
        "resume_ttft_ms": {"n": len(resume), "p50": pct(resume, 50), "p90": pct(resume, 90),
                           "p99": pct(resume, 99),
                           "mean": statistics.fmean(resume) if resume else None},
        "first_turn_ttft_ms": {"n": len(first), "p50": pct(first, 50), "p99": pct(first, 99)},
        "session_completion_s": {"p50": pct(complete_s, 50), "p99": pct(complete_s, 99)},
        "session_llm_s": {"p50": pct(llm_s, 50), "p99": pct(llm_s, 99)},
        "sessions_meeting_slo": slo_ok,
        "sessions_meeting_slo_per_hour": slo_ok / max(1e-9, args.duration - warm) * 3600,
        "slo_ttft_ms": args.slo_ttft_ms,
        "server": {
            "retention": {k[len("retention_"):]: delta(k) for k in retention_keys},
            "preemptions": delta("preemptions_total"),
            "tokens_recomputed_by_preemption": delta("tokens_recomputed"),
            "cache_block_hit_rate_after": sa.get("cache_block_hit_rate"),
            "cache_blocks_reused": delta("cache_blocks_reused"),
            "cache_blocks_required": delta("cache_blocks_required"),
            "blocks_total": sa.get("blocks_used", 0) + sa.get("blocks_free", 0),
        },
        "per_replica_after": after.get("per_replica"),
        # Server steps >= slow_step_ms during this cell (the scheduler clock is
        # time.monotonic, which is system-wide, so it compares with ours).
        "slow_steps": [x for x in after.get("scheduler", {}).get("slow_steps", [])
                       if isinstance(x, dict) and x.get("at", 0) >= args.t0],
        "slow_step_count": delta("slow_step_count"),
        "config": {k: v for k, v in vars(args).items() if k != "t0"},
        "turn_records": [asdict(t) for t in col.turns],
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ret = res["server"]["retention"]
    hist, cached = ret.get("resume_history_blocks"), ret.get("resume_cached_blocks")
    if isinstance(hist, (int, float)) and hist:
        ret["resume_block_hit_rate"] = cached / hist
    path = out / f"agent_{args.label}_{args.regime}_n{args.agents}.json"
    path.write_text(json.dumps(res, indent=1, default=str))
    short = {k: res[k] for k in ("label", "regime", "agents", "turns_sent", "turns_failed",
                                 "sessions_completed", "resume_ttft_ms",
                                 "session_completion_s", "sessions_meeting_slo")}
    short["recomputed"] = res["server"]["retention"].get("resume_recomputed_tokens")
    short["pinned_block_s"] = res["server"]["retention"].get("pinned_block_seconds")
    short["offload_bytes_in"] = res["server"]["retention"].get("offload_bytes_in")
    print(json.dumps(short), flush=True)
    return res


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--replicas", default="",
                   help="comma-separated replica base URLs when --url is a router")
    p.add_argument("--label", required=True)
    p.add_argument("--regime", choices=sorted(REGIMES), default="medium")
    p.add_argument("--agents", type=int, default=16)
    p.add_argument("--duration", type=float, default=180)
    p.add_argument("--warmup", type=float, default=20)
    p.add_argument("--system-tokens", type=int, default=1000)
    p.add_argument("--task-tokens", type=int, default=200)
    p.add_argument("--output-tokens", type=int, default=64)
    p.add_argument("--min-turns", type=int, default=4)
    p.add_argument("--max-turns", type=int, default=10)
    p.add_argument("--wait-sigma", type=float, default=1.0)
    p.add_argument("--slo-ttft-ms", type=float, default=1000)
    p.add_argument("--max-context-chars", type=int, default=32000,
                   help="per-session context budget; keep under the server's prompt cap")
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--seed", type=int, default=20261213)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default=None,
                   help="model name to send; vLLM/SGLang need their --served-model-name")
    p.add_argument("--no-session-hints", dest="session_hints", action="store_false",
                   help="omit session_id/session_returns/tool (for other engines)")
    return p


def main(argv=None):
    return asyncio.run(main_async(build_parser().parse_args(argv)))


if __name__ == "__main__":
    main()
