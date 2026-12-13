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

**Missing.** The job was preempted during the OFFLOAD arm. OFFLOAD with slow
waits and the whole ADAPTIVE arm were resubmitted as jobs 17099756 and 17099755.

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
