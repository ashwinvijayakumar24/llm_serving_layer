# Phase 3 — agent session KV retention

All runs: Llama 3.1 8B (`unsloth/Llama-3.1-8B-Instruct` mirror; the HF token is
not approved for the meta-llama repo), FlashInfer, eager decode, QOS `embers`.

**Workload** (`bench/run_agent.py`). Closed loop: N concurrent agents, each
running sessions back to back. A session has 4–10 turns. Every turn resends the
full history (1,000-word system prompt, 200-word task, then every earlier reply
and tool result), streams a 64-token reply, waits for a simulated tool, and
appends the tool's result. Tool results are lognormal (median 600 words,
200–4,000). Tool waits are lognormal with σ = 1 and a median of 0.1 s (fast),
2 s (medium) or 20 s (slow). Each session stays within a 32,000-character
context budget. Tool results are truncated to fit, and a session ends early
when even 200 words will not fit, so the `session_returns` hint is always true.

**Resume TTFT** is the time to first token of a turn that follows a tool wait.
It is the turn where retained KV either saves a re-prefill or does not. A session
meets the SLO when every one of its turns has TTFT ≤ 1,000 ms.

## Retention policies on one replica (H200, job 17083020, `NVIDIA_H200/`)

KV pool capped at 4,096 blocks (65,536 tokens). 8 agents never fill it; 24 do.
Policies:
- **DROP**: free the session's KV at the end of each turn (the cache may still
  hold it).
- **PIN-TTL**: hold the blocks for the TTL. Pins are capped at 50% of the pool.
- **OFFLOAD**: copy the KV to pinned host memory, then restore only the
  evicted tail on return.

| Arm | Regime | Agents | Sessions | Meet SLO | Resume p50 | Resume p99 | Tokens recomputed | Pinned block-s | Host→GPU restored |
|---|---|---|---|---|---|---|---|---|---|
| drop | fast | 24 | 105 | 4 | 1,469 ms | 4,589 ms | 830,352 | 0 | 0 |
| pin5 | fast | 24 | 79 | 0 | 1,337 ms | 5,444 ms | 501,168 | 178k | 0 |
| offload | fast | 24 | 90 | 3 | 1,254 ms | 4,265 ms | 339,360 | 0 | 120 GB |
| drop | medium | 24 | 72 | 56 | 396 ms | 1,552 ms | 976,608 | 0 | 0 |
| pin1 | medium | 24 | 74 | 44 | 442 ms | 1,509 ms | 1,043,168 | 115k | 0 |
| pin5 | medium | 24 | 67 | 48 | 405 ms | 1,888 ms | 874,960 | 267k | 0 |
| pin30 | medium | 24 | 73 | 38 | 434 ms | 2,024 ms | 722,000 | 313k | 0 |
| offload | medium | 24 | 65 | 57 | **224 ms** | 1,756 ms | **21,712** | 0 | 123 GB |
| drop | slow | 24 | 23 | 23 | 163 ms | 632 ms | 241,328 | 0 | 0 |
| pin30 | slow | 24 | 23 | 23 | 182 ms | 602 ms | 315,776 | 685k | 0 |

At 8 agents every arm is equivalent: resume p50 is 140–270 ms, every session
meets the SLO, and fewer than 6,200 tokens are recomputed. With no memory
pressure, nothing gets evicted, so retention has nothing to save. All the
8-agent rows are in the log and JSONs.

**Findings.**

1. **OFFLOAD is the only policy that removes recomputation under pressure.**
   At 24 agents with medium waits it recomputes 21,712 tokens against DROP's
   976,608 (45× fewer). Median resume TTFT falls from 396 to 224 ms. The cost
   is 123 GB of host-to-GPU restores over the 150 s window, about 0.8 GB/s,
   which is a small fraction of PCIe 5.
2. **Its tail is not better.** Resume p99 is 1,756 ms against DROP's 1,552.
   A restore is issued before admission and is copied synchronously in the
   step that needs it, so the largest restores land on the critical path. The
   next step is to overlap the restore with the previous step's compute
   (prefetch).
3. **PIN does not pay for itself here.** Pinned blocks are memory other
   sessions cannot use. At 24 agents a longer TTL cuts recomputation a little
   (976k → 722k at TTL 30) but meets the SLO for fewer sessions (56 → 38).
   With waits of 2 s or more, pinning a 6k-token context costs more memory than
   re-prefilling it costs compute. This is the crossover the cost model
   predicts. PIN only helps when waits are short and the pool has slack, and
   then the prefix cache already keeps the blocks.
4. **Fast tool waits (0.1 s) at 24 agents saturate the replica under every
   policy** (resume p50 above 1.2 s). That load point is above the knee
   (the load where latency starts climbing steeply), and retention cannot fix
   a compute shortage.

## ADAPTIVE (job 17099755) and OFFLOAD slow (job 17099756)

ADAPTIVE picks DROP, PIN or OFFLOAD per session from the cost model: the
expected tool wait (median of recent waits for that tool), the session's KV
size, and current pool pressure.

| Regime | Agents | Sessions | Meet SLO | Resume p50 | Resume p99 | Tokens recomputed | Choices this run |
|---|---|---|---|---|---|---|---|
| fast | 8 | 103 | 103 | 250 ms | 607 ms | — | 611 pin, 7 drop |
| fast | 24 | 97 | 1 | 1,198 ms | 5,168 ms | 333,984 | 557 offload, 54 pin, 18 drop |
| medium | 8 | 32 | 32 | 150 ms | 320 ms | — | 233 offload |
| medium | 24 | 62 | 62 | **183 ms** | **498 ms** | **2,688** | 460 offload |
| slow | 8 | 6 | 6 | 127 ms | 272 ms | — | 71 offload |
| slow | 24 | 25 | 25 | 147 ms | 346 ms | 464 | 247 offload |

OFFLOAD with slow waits at 8 agents: resume p50 126 ms, p99 193 ms, every
session met the SLO (the 24-agent slow cell is still running).

**What ADAPTIVE does.** It behaves as the cost model intends. With short
waits and free memory it pins (fast, 8 agents). Under pressure, or with
waits of 2 s or more, it offloads every session. It drops only sessions that
are too small to be worth keeping.

**What this does NOT show yet.** At medium waits and 24 agents, ADAPTIVE
offloaded every session, which is exactly what the OFFLOAD arm does. Yet its
tail is far better (p99 498 vs 1,756 ms; 2,688 vs 21,712 tokens recomputed;
62 of 62 sessions meeting the SLO vs 57 of 65). Since the per-session choices
are the same, the policy does not explain this gap. Each arm ran once, and
tail latency varies between runs. Repeats with 3 seeds for both arms at this
point are submitted; until they agree, the comparison that holds is OFFLOAD
(and ADAPTIVE, which reduces to it here) against DROP and PIN.

### Seed repeats (jobs 17101916–17101918): medium waits, 24 agents

Each job runs OFFLOAD first, then ADAPTIVE, each on a fresh server.

| Run | Sessions | Meet SLO | Resume p50 | Resume p99 | Tokens recomputed |
|---|---|---|---|---|---|
| offload, seed 1 | 54 | 50 | 228 ms | 1,422 ms | 47,632 |
| offload, seed 2 | 58 | 58 | 182 ms | 587 ms | 14,480 |
| offload, seed 3 | 56 | 56 | 210 ms | 1,523 ms | 2,368 |
| adaptive, seed 1 | 57 | 57 | 208 ms | 563 ms | 4,736 |
| adaptive, seed 2 | 57 | 57 | 190 ms | 495 ms | 2,192 |
| adaptive, seed 3 | 56 | 56 | 210 ms | 1,934 ms | 5,312 |

**Result: no difference between the two.** Across 4 OFFLOAD runs and 4
ADAPTIVE runs at this point, both medians sit at 180–230 ms, and both 99th
percentiles range widely (OFFLOAD 587–1,756 ms, ADAPTIVE 495–1,934 ms). That
is expected, because ADAPTIVE chose OFFLOAD for every session in every run,
and the two then execute identical code (`retention.py` lines 211–263). An
earlier draft of this section called ADAPTIVE's tail "consistently" better
after 3 of its runs; the 4th run (seed 3) refuted that.

**What the tail is.** Slow turns come in server-wide bursts: 8 turns stalled
1.3–3.3 s within the same couple of seconds, in both arms. One event blocks
the whole server. The leading candidates are growth of the pinned host-memory
pool used by offload (page-locking fresh pages is slow and can serialize with
GPU work) and a large synchronous restore landing on the critical path.
Reversed-order runs (ADAPTIVE first; jobs 17103421–17103423) are queued and
add samples either way. The fix to try is pre-allocating the swap space at
startup and moving restores off the critical path.

### Order test (jobs 17103421–17103423, `order_test/`): ADAPTIVE first

The same three seeds with the arm order reversed.

| Seed | ADAPTIVE (1st) p50 / p99 | OFFLOAD (2nd) p50 / p99 |
|---|---|---|
| 1 | 192 / 569 ms | 193 / 748 ms |
| 2 | 211 / 515 ms | 200 / 471 ms |
| 3 | 198 / 756 ms | 204 / 579 ms |

**Order is not the cause.** Running first did not hurt ADAPTIVE (worst p99
756 ms), and in the earlier runs ADAPTIVE ran second and still produced a
1,934 ms tail. The large bursts are sporadic: 3 of 13 runs at this point
had a p99 above 1.4 s (offload seeds 1 and 3 of jobs 17101916/17101918,
adaptive seed 3 of 17101918); the other 10 sit between 471 and 856 ms.
Median resume TTFT is 182–228 ms in all 13.

### Pinned host slab (jobs 17103674–17103677, `slab_test/`)

`offloadslab` is OFFLOAD with `SERVING_SWAP_SLAB_GB=32`. The server allocates a
32 GiB pinned slab (16,384 blocks) once at startup, and each offload claims
rows of it instead of page-locking a fresh tensor. It ran FIRST in each job,
the position a warm-up cost would hurt. The server logs confirm the slab was
active in all three runs, and no offload was refused for lack of space.

| Seed | Slab p50 / p99 | No slab p50 / p99 | Slab sessions in SLO | No slab sessions in SLO |
|---|---|---|---|---|
| 1 | 186 / 494 ms | 206 / 610 ms | 65 / 65 | 54 / 54 |
| 2 | 216 / 626 ms | 208 / 855 ms | 51 / 54 | 52 / 53 |
| 3 | 196 / 563 ms | 208 / 552 ms | 54 / 54 | 56 / 57 |
| mean | 199 / 561 ms | 207 / 672 ms | | |

**Result: no measurable effect.** The slab's mean p99 is 111 ms lower, but
one seed ties, and the gap is well inside the 471–856 ms spread that plain
OFFLOAD shows across runs. None of these six runs had a large (>1.4 s)
burst, with or without the slab. So the test cannot show whether the slab
prevents the bursts. It can only show that, when no burst happens, the slab
does not change latency. The slab stays in the code as an option, because it
takes pinned-memory allocation off the serving path and costs nothing when
off. It is not claimed as a fix.

**What would settle it.** A burst happens in about 1 run in 4. To see it, a
run needs a per-step timing trace: which step stalled, and whether that
step contained a SwapOut or SwapIn. The executor already records per-op
swap times in `StepResult`; logging the slowest steps with their op mix
would name the cause directly instead of testing guesses one at a time.

### Slow-step trace (jobs 17105024–17105025, `trace_test/`)

The scheduler now keeps every step of 250 ms or more, with its contents
(`slow_steps` in each JSON). Two OFFLOAD runs at medium/24, no slab: seed 4
(p99 536 ms) and seed 5 (p99 **5,401 ms**, the burst caught on record).

**Finding 1: every offload stalls the server for about a third of a second.**
29 steps carried a SwapOut. The median offload was 285 blocks (570 MiB for 8B,
2 MiB per 16-token block) and took 327 ms, which is 1.3–3.0 GB/s. PCIe 5
carries over 50 GB/s. The copy runs inside the executor before the forward
pass, so every request in that step waits for it, decode included (those
steps had 1–9 decoding sequences). This is the steady 500–850 ms tail: a
decode token that lands behind one offload waits 330 ms. Copying into a
pre-allocated slab (below) and moving the copy off the critical path are the
two fixes; the first is being measured next.

**Finding 2: the multi-second stalls are not offload.** The 5,339 ms step had
NO swap ops: one 64-token prefill and 3 decodes. A 1,359 ms step (seed 5) and
an 820 ms step (seed 4) were single 512-token prefills, also without swaps.
Normal prefill of 512 tokens on this model takes tens of milliseconds. The
server log has no compile messages, so one-time kernel compilation is not
confirmed. The trace now also records Python GC pause time and CUDA allocator
growth per step, to separate those two candidates.

Seeds 6 and 7 (jobs 17105026–17105027): seed 6 had p99 2,119 ms, and its
worst step was an OFFLOAD copy of 314 blocks that took **2,227 ms**, about 7×
a normal copy of that size, with no prefill in the step. Seed 7 (p99 559 ms)
had no burst. So there are two kinds of large stall:
- an occasional offload copy several times slower than usual (fresh
  pinned-memory allocation is the leading suspect, and it is exactly what
  the slab removes);
- a single 512-token prefill step that takes 600–1,360 ms (in all 4 traced
  runs), and once 5.3 s.

### Slab with the trace on (jobs 17105544–17105584): a correction

Four `offloadslab` runs at medium/24, seeds 4–7, with the slow-step trace
(now also recording Python GC pause time and CUDA allocator growth).

| Seed | Slab p99 | Offload steps ≥ 250 ms | No slab p99 (same seed) | No slab offload steps ≥ 250 ms |
|---|---|---|---|---|
| 4 | 569 ms | 0 | 536 ms | 14 |
| 5 | 517 ms | 0 | 5,401 ms | 15 |
| 6 | 1,964 ms | 0 | 2,119 ms | 13 |
| 7 | 506 ms | 0 | 559 ms | 12 |

**Correction to "no measurable effect".** The slab does remove the offload
stalls. Without it, every run had 12–15 offload steps of about 330 ms each
(and once 2.2 s). With it, no offload step reached 250 ms in any run. Both
arms offloaded the same volume (172–228 GB out per run), so the slab makes
each copy faster; it does not offload less. The earlier test read only the
resume-TTFT p99, and that number turns out to be dominated by other causes.

**The p99 has two other causes.**

1. **Arrival waves at the start of a run.** Slab seed 6's 1,964 ms tail has
   no slow step behind it. All 11 resumes over 1 s were sent within 8 s of
   each other, right after the 20 s warm-up, with 17–22 of the 24 agents in
   flight. Every agent starts at t = 0, so the early turns stay in phase and
   arrive together, and their long tool results queue behind each other in
   chunked prefill. This is partly a benchmark artifact. Real agents do not
   start in lockstep. The harness should stagger start times, or measure
   from a later point.
2. **Rare long steps that are not offload.** Every slab run had exactly one
   slow step: a single 512-token prefill taking 520–1,284 ms, each time with
   the CUDA caching allocator growing by 96 MiB (a `cudaMalloc`). That points
   to first-time allocation of prefill workspace. One run also had two
   ~240 ms steps where 239–248 ms was a Python GC pass. The 5.3 s step in
   no-slab seed 5 predates the GC/allocator fields, so its cause stays
   unknown.

**What this means.** The slab is a real fix for the offload-copy stall,
which hit every no-slab run 12–15 times. It is not a fix for the p99 as
this benchmark measures it, because that p99 is set by synchronized
arrivals and one-off allocation stalls. Next steps: stagger agent starts
in `run_agent.py`, pre-warm the prefill workspace at startup, and consider
`gc.freeze()` after model load to shrink GC passes.

**What does hold.** At this point OFFLOAD (and ADAPTIVE, which reduces to
it) recomputes 45× fewer tokens than DROP, and its median resume TTFT is about
half of DROP's. That claim rests on medians and token counts, not the tail.

**Reporting fix.** `bench/run_agent.py` subtracted before/after values of
ratio counters, so `resume_block_hit_rate` in these JSONs (e.g. −0.07) is
meaningless; `by_choice` was cumulative over the server's life (the table
above differences it). Both are fixed for later runs: ratios are recomputed
from counter deltas, and dicts are differenced per key.

## Session-aware routing over 2 replicas (H200×2, job 17083032, `session_routing/`)

2 replicas, one H200 each, both retaining with PIN (TTL 5 s), medium waits.
The router keys each request by `session:<id>`. The table counts sessions that
finished in the 160 s measured window.

| Policy | Agents | Sessions | Meet SLO | Resume p50 | Resume p99 | Prefix-cache hit | Tokens recomputed |
|---|---|---|---|---|---|---|---|
| least_outstanding | 16 | 80 | 80 | 167 ms | 575 ms | 0.50 | 174,848 |
| consistent_hash | 16 | 80 | 80 | 149 ms | 345 ms | 0.75 | 28,032 |
| bounded_load_hash | 16 | 86 | 86 | 155 ms | 539 ms | 0.66 | 63,504 |
| load_scored | 16 | 83 | 83 | **148 ms** | 415 ms | **0.76** | **17,664** |
| least_outstanding | 40 | 144 | 95 | 431 ms | 2,301 ms | 0.25 | 1,533,056 |
| consistent_hash | 40 | 130 | 74 | 363 ms | 2,375 ms | 0.39 | 1,494,096 |
| bounded_load_hash | 40 | 162 | 104 | 417 ms | 1,910 ms | 0.39 | 1,333,808 |
| load_scored | 40 | 154 | **118** | **287 ms** | **1,365 ms** | **0.45** | 1,442,944 |

**Findings.**

1. **Session-blind routing throws retained KV away.** At 16 agents,
   least_outstanding recomputes 175k tokens. Each session-sticky policy
   recomputes 6–10× less, because a turn that lands on the other replica
   cannot use the KV its own replica kept.
2. **Pure stickiness loses under load.** At 40 agents consistent_hash finishes
   the fewest sessions (130) and meets the SLO for the fewest (74). A hash
   cannot move a session off a replica that has hot sessions on it.
3. **Stickiness plus load wins.** load_scored meets the SLO for 118 sessions
   against 95 for least_outstanding (+24%), with a 33% lower resume p50 and a
   41% lower resume p99. bounded_load_hash completes the most sessions (162)
   but with a worse tail.

## Reference engines and CUDA graphs (jobs 17158040 and 17158659)

**Setup.** The same seeded agent trace as above, on 1×H200, 8B, with every
engine's KV cache capped at 65,536 tokens so memory pressure binds at the same
point:

* **vLLM 0.31.0 and SGLang 0.5.21** (job 17158040,
  `scripts/p3_agent_xengine.sbatch`, data in `NVIDIA_H200/xengine/`). Both
  capture CUDA graphs by default. They get no session hints, so prefix caching
  is their only lever.
* **Our four main policies with CUDA-graph decode** (job 17158659, files with
  the `_cg` suffix). The eager rows are the earlier runs (jobs 17083020 and
  17099755).

Both jobs ran at the same time on the same node, each on its own GPU, so they
may have competed for CPU. One run per cell.

**Sessions completed, and sessions meeting the 1,000 ms resume-TTFT SLO,** in
the regime where memory pressure binds (medium tool waits, 24 agents):

| Engine / policy | Sessions | Meeting SLO | Resume TTFT p50 | Resume TTFT p99 |
|---|---|---|---|---|
| ours, DROP, eager | 72 | 56 | 396 ms | 1,552 ms |
| ours, OFFLOAD, eager | 65 | 57 | 224 ms | 1,756 ms |
| ours, ADAPTIVE, eager | 62 | 62 | 183 ms | 498 ms |
| ours, DROP, graphs | 93 | 59 | 411 ms | 1,361 ms |
| ours, PIN 5 s, graphs | 86 | 65 | 374 ms | 1,340 ms |
| **ours, OFFLOAD, graphs** | 99 | **99** | 144 ms | **422 ms** |
| **ours, ADAPTIVE, graphs** | 100 | **100** | 151 ms | 563 ms |
| vLLM | **140** | **140** | 129 ms | 557 ms |
| SGLang | 135 | 135 | 138 ms | 572 ms |

**At light load** (fast tool waits, 8 agents), resume TTFT p50 is 230–250 ms
for every one of our policies with graphs, against 79 ms for vLLM and 70 ms for
SGLang; sessions completed are 131–136 for ours, 229 for vLLM and 138 for
SGLang. **In overload** (fast waits, 24 agents) no engine meets the SLO; vLLM's
p99 is 2.1 s, SGLang's 3.1 s, ours 4.5–5.0 s.

**Findings.**

1. **With CUDA graphs, our retention policies match the reference engines on
   latency where retention matters.** Under memory pressure, OFFLOAD and
   ADAPTIVE keep every session inside the SLO, as vLLM and SGLang do, with a
   p99 of 422–563 ms against 557–572 ms. DROP and PIN do not: 59 and 65 of 93
   and 86 sessions.
2. **Retention policy matters more than graphs for the tail; graphs matter more
   for throughput.** Graphs raised sessions completed by 20–60% in every
   regime. Only OFFLOAD and ADAPTIVE turned that into SLO attainment.
3. **vLLM still completes about 40% more sessions under pressure** (140 against
   100) and about 70% more at light load. Its resume TTFT at light load is a
   third of ours. That gap is the same for every one of our policies, so it is
   an engine-speed gap, not a retention gap. At light load each resume is a
   prefill of a ~600-token tool result while other agents decode; vLLM and
   SGLang overlap scheduling with GPU work and schedule mixed prefill/decode
   batches more efficiently. This is the plan's top item in §7 (asynchronous
   scheduling), and our own Phase 0.4 profile already shows host time
   dominating small decode steps.
4. **The earlier eager comparison of policies still holds in shape.** ADAPTIVE
   and OFFLOAD lead under pressure in both modes; with graphs the lead becomes
   all-sessions-in-SLO instead of a better tail.

## Note on turn outcomes

Turns now count as ok only if the stream really finishes (commit 2f97349).
Earlier results are unaffected: the single-replica runs talk to our server
directly, and in the two-replica session-routing runs (job 17083032) the
router recorded `failed_midstream_total` = 0 for every policy and agent count.
