# Tensor parallelism (Phase 1A) — correctness gate on H200

**Job:** 17082209, 2× H200 (NVLink), code `1f5426b`. TP=4 did not run in this job: it was given 2 GPUs, so ranks 2–3 failed with "invalid device ordinal". The 4-GPU throughput benchmark (job 17081615) is still queued.

## Correctness: TP=2 is token-identical to TP=1

| Model | Prompts identical to TP=1 | Weights per rank |
|---|---|---|
| Llama 3.2 3B | 8 / 8 | 6.4 GB → 4.0 GB |
| Llama 3.1 8B | 8 / 8 | 16.1 GB → 8.6 GB |

Weights per rank are not exactly half: the embedding table and norms are replicated, and only the vocabulary-parallel output head and the attention and MLP matrices are split.

## Latency: TP=2 is slower per decode step, and that is expected here

| Model | TP=1 step (ms) | TP=2 step (ms) | Collectives per run |
|---|---|---|---|
| 3B | 13.7 | 18.6 | 11,760 all-reduce |
| 8B | 15.5 | 20.8 | 13,440 all-reduce |

Megatron-style TP adds two all-reduces per layer per step: 64 per step for the 32-layer 8B. On H200 an eager 8B decode step is already launch-bound: 57–66% of it is GPU idle time (results/p04_profile). Each all-reduce adds another launch, plus a synchronisation between the two GPUs, and splitting the matrices saves almost nothing, because the GPU was not the bottleneck. So TP=2 adds about 5 ms per step.

The general lesson: **tensor parallelism buys memory capacity and compute per token. It does not buy latency for a model that already fits on one GPU and is launch-bound.** For 8B on H200, the right production answer is TP=1 replicas with CUDA-graph decode (7.7 ms per step, results/p05_cuda_graph). TP is for models that do not fit, like a 70B model, or for when the step is compute-bound.

## Next

- ~~Capture the TP decode step in a CUDA graph.~~ Done: tp=2 8B decode 21.7 → 6.75 ms (job 17101841, below).
- The served throughput comparison (TP 1, 2 and 4 on NVLink, and on L40S over PCIe) is jobs 17081615 and 17081960, both queued.

## CUDA graphs under TP (H200×2, job 17082991, `NVIDIA_H200/graphs/`)

`gate_model.py --mode tp [--graphs]`: greedy tokens on 8 prompts are compared
with the tp=1 eager reference, and decode step latency is measured over 64 steps.

| Model | Config | Batch 1 | Batch 16 | Batch 64 | Tokens vs tp=1 eager |
|---|---|---|---|---|---|
| 8B | tp=1 eager | 15.48 ms | 15.86 ms | 16.87 ms | reference |
| 8B | tp=1 graphs | **7.37 ms** | 8.20 ms | 8.86 ms | 8/8 identical |
| 8B | tp=2 eager | 20.52 ms | 20.77 ms | 21.20 ms | 8/8 identical |
| 8B | tp=2 graphs | HANG | — | — | — |
| 3B | tp=1 eager | 13.49 ms | 13.48 ms | 13.59 ms | reference |
| 3B | tp=1 graphs | **4.92 ms** | 5.54 ms | 5.88 ms | 8/8 identical |
| 3B | tp=2 graphs | HANG | — | — | — |

**Findings.**

1. tp=1 graphs reproduce the Phase 0.5 result through this path: 2.1× (8B)
   and 2.7× (3B) at batch 1, with identical tokens.
2. tp=2 eager is still slower than tp=1 eager (20.5 vs 15.5 ms). At this size,
   decode on H200 is launch-bound, and TP adds 2 all-reduces per layer
   without removing any launches.
3. **tp=2 with graphs hangs.** Both ranks stopped making progress, and the
   NCCL watchdog aborted them after 480 s. The hang is in capturing or
   replaying graphs that contain `dist.all_reduce`. It is being diagnosed with
   a minimal reproduction (capture of a lone all-reduce, in both capture error
   modes). The serving path's TP graphs (`SERVING_CUDA_GRAPHS=1` with
   `SERVING_TP>1`) must not be used until that passes.

   **Update (diagnosis jobs 17099900 and 17101839, `diag/`).** The graphs were
   never the problem. A lone all-reduce captured in a CUDA graph is correct
   in all three capture modes (global, thread_local, relaxed): first replay
   72–89 µs, warm replay about 10 µs, against 24 µs for an eager all-reduce.
   The hang was at shutdown. When a graph that holds NCCL work is still alive,
   `destroy_process_group` never returns (job 17099900, exit 124). Releasing
   the graphs and calling a barrier before destroying the group fixes it:
   job 17101839 shut down cleanly in 0.4–0.5 s in every mode. The gate script
   now does this, and it also writes its results before teardown.

### Re-run with the teardown fix (job 17101841, same node type)

| Model | Config | Batch 1 | Batch 16 | Batch 64 | Tokens vs tp=1 eager |
|---|---|---|---|---|---|
| 8B | tp=1 eager | 15.28 ms | 15.51 ms | 15.81 ms | reference |
| 8B | tp=1 graphs | 7.36 ms | 8.20 ms | 8.86 ms | 8/8 identical |
| 8B | tp=2 eager | 21.71 ms | 22.42 ms | 22.35 ms | 8/8 identical |
| 8B | tp=2 graphs | **6.75 ms** | 7.56 ms | 8.21 ms | 8/8 identical |
| 3B | tp=1 eager | 13.58 ms | 13.76 ms | 14.06 ms | reference |
| 3B | tp=1 graphs | 4.92 ms | 5.54 ms | 5.88 ms | 8/8 identical |
| 3B | tp=2 eager | 19.12 ms | 19.07 ms | 19.51 ms | 8/8 identical |
| 3B | tp=2 graphs | 5.12 ms | 5.72 ms | 5.99 ms | 8/8 identical |

**Findings.**

1. **Graphs make TP pay off for the 8B model.** tp=2 goes from 21.7 ms
   (eager) to 6.75 ms, a 3.2× cut. It is now 8% faster than tp=1 with graphs
   (7.36 ms). Without graphs, tp=2 was 42% slower than tp=1, because each of
   the 2 all-reduces per layer adds launch and sync overhead to a step that is
   already launch-bound.
2. **For 3B, tp=2 graphs are 4% slower than tp=1 graphs** (5.12 vs 4.92 ms).
   The per-GPU matmuls are too small to gain from splitting, so the
   all-reduces (about 10 µs each when replayed, 56 per step) are pure cost.
3. Tokens are identical to tp=1 eager in every configuration.
4. The serving path (`SERVING_CUDA_GRAPHS=1` with `SERVING_TP=2`) uses the
   same capture code. It is unblocked, and a served benchmark is next.

## TP serving curves on L40S (job 17081960, `serving/NVIDIA_L40S/`)

8B, 4×L40S, `bench.run_p2` open loop, 2,048-token prompts, 128 output tokens,
SLO 2,000 ms TTFT / 150 ms ITL.

| Rate (req/s) | tp=1 TTFT p50 / ITL p50 | tp=2 TTFT p50 / ITL p50 | tp=4 TTFT p50 / ITL p50 |
|---|---|---|---|
| 1 | 397 ms / 134 ms | 315 ms / 117 ms | 335 ms / 122 ms |
| 4 | 310 ms / 172 ms | 231 ms / 126 ms | 250 ms / 133 ms |
| 8 | 26.4 s / 296 ms | 853 ms / 223 ms | 1.18 s / 237 ms |
| 12 | 55.8 s / 303 ms | 35.8 s / 231 ms | 790 ms / 164 ms |
| 16 | 82.4 s / 308 ms | 57.4 s / 234 ms | 7.6 s / 166 ms |

**Findings.**

1. **TP buys capacity on L40S, not per-token speed.** The knee moves from
   about 4 req/s (tp=1) to about 8 (tp=2) to about 12 (tp=4). This is the
   memory argument for TP: more aggregate HBM bandwidth and more KV pool.
   Unlike H200, the L40S is bandwidth-bound for 8B (Phase 0.4: 7% idle at
   batch 1), so splitting the weights helps.
2. **ITL is far above the kernel time everywhere** (117–134 ms at 1 req/s
   against a ~25 ms eager L40S decode step for 8B). Most of the per-token time is
   the time of several engine steps per token, not one. On H200, CUDA graphs
   cut that gap from 83 to 38 ms (results/p05_cuda_graph, job 17099904),
   because every step in it is launch-bound.
3. Attainment against 150 ms ITL is low in every arm for the same reason, so
   goodput is not a useful comparison here. TTFT p50 and ITL p50 are.
   The driver exits non-zero because it flagged cells as not steady state,
   which is why the log says "sweep failed" for tp=4. The data is complete.
