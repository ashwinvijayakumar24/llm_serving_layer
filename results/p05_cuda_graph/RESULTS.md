# Phase 0.5 — CUDA-graph decode

**Job:** 17082042, PACE `gpu-h200`, QOS `embers`, 1× H200, code `c70243e`.
**Artifacts:** `cuda_graph_weights_NVIDIA_H200.json` (Llama 3.2 1B), `cuda_graph_Llama-3.1-8B-Instruct_NVIDIA_H200.json`, `gate_cuda_graph_17082042.log`.
**Method:** the same scheduler and FlashInfer backend, with and without `DecodeGraphRunner`. Steady decode at context 1024. Each figure is the median over 64 steps, measured by wall clock around `Scheduler.step()`, so it includes scheduling, metadata and sampling.

## Correctness

24 requests with staggered prompt lengths (17 to 868 tokens), greedy, 64 output tokens each, run eagerly and with graphs. That covers 63 graph replays with 475 padded rows.

| Model | Token-identical requests |
|---|---|
| 1B | 24 / 24 |
| 8B | 24 / 24 |

Bit-identity was not assumed: padded batch shapes can change which cuBLAS kernel runs. It held here. The padding rows write only into the reserved scratch block, so they cannot corrupt a real sequence's KV.

## Speed (decode step, ms)

| Model | Batch | Eager | Graph | Speedup | Graph tokens/s |
|---|---|---|---|---|---|
| 1B | 1 | 8.24 | 2.61 | 3.15× | 383 |
| 1B | 8 | 8.73 | 2.93 | 2.98× | 2,729 |
| 1B | 32 | 10.12 | 3.58 | 2.83× | 8,950 |
| 1B | 64 | 12.00 | 4.38 | 2.74× | 14,618 |
| 8B | 1 | 15.89 | 7.68 | 2.07× | 130 |
| 8B | 8 | 16.43 | 8.67 | 1.89× | 923 |
| 8B | 32 | 17.83 | 10.33 | 1.73× | 3,097 |
| 8B | 64 | 19.63 | 12.63 | 1.55× | 5,068 |

Capturing all seven batch sizes takes 0.19 s (1B) and 0.36 s (8B).

## How close to the hardware

Run 3 of the profiler (`results/p04_profile/*_run3.json`, job 17081961) measured true kernel time for the same eager steps: 6.9 ms (batch 1) to 8.8 ms (batch 64) for 8B on H200. With graphs, the batch-1 step is 7.7 ms, within about 12% of pure kernel time. The launch overhead is essentially gone.

At batch 64, the graph step is 12.6 ms against 8.8 ms of kernels. The remaining ~4 ms is host work done before each replay: building the page table in Python and FlashInfer's `plan()`. That is the next target.

## What this does not show

- These are decode-step numbers through the scheduler, not a served workload with arrivals. The serving-level comparison (eager vs graphs, same open-loop sweep) is a separate run.
- Prefill and mixed steps stay eager by design, so the end-to-end gain depends on how much of the workload is pure decode.

## L40S: the gain follows the GPU-idle share, as predicted

**Job:** 17082043, 1× L40S, code `c70243e`. Artifacts: `cuda_graph_*_NVIDIA_L40S.json`, `gate_cuda_graph_17082043.log`. Kernel times are from profiler run 3 (job 17081965, `results/p04_profile/*_L40S_run3.json`).

Correctness was the same as on H200: 24/24 requests token-identical for both models.

| Model | Batch | Eager (ms) | Graph (ms) | Speedup | Kernel time (ms) | GPU idle share, eager |
|---|---|---|---|---|---|---|
| 1B | 1 | 8.97 | 4.78 | 1.88× | 4.74 | 48% |
| 1B | 64 | 13.92 | 9.63 | 1.45× | 6.46 | 62% |
| 8B | 1 | 25.03 | 23.26 | 1.08× | 23.23 | 7% |
| 8B | 64 | 45.81 | 40.65 | 1.13× | 30.13 | 36% |

This is the prediction from the profile, written down before the run, coming true. The speedup is large where the GPU sat idle and small where it did not:
- 8B on L40S spends only 7% of a batch-1 step idle, so graphs save little.
- The graph step at batch 1 (23.26 ms) equals the measured kernel time (23.23 ms). Graphs removed all the launch overhead, and what remains is the GPU's own floor.

The same code gives 2.07× on H200 for 8B and 1.08× on L40S. That difference has nothing to do with the code. The H200 is faster, so it outruns the Python host and waits on it; the L40S is the bottleneck itself.

## Serving benchmark, eager vs graphs (H200, job 17082709, `serving/NVIDIA_H200/`)

8B, 512-token prompts, 256 output tokens, SLO 1,000 ms TTFT / 50 ms ITL.

**Only the eager arm ran.** The graphs server ran out of memory during capture
(43 MiB free on a 140 GiB H200). The KV pool is sized automatically from total
VRAM minus weights minus a fixed 2 GiB activation headroom (62,917 blocks), and
that left nothing for the graph memory pool or the per-size FlashInfer
workspaces. Fixed: with `SERVING_CUDA_GRAPHS=1` the sizing now reserves an extra
`SERVING_GRAPH_HEADROOM_GB` (default 4 GiB). The benchmark is resubmitted.

**Eager baseline.** TTFT p50 is 161–254 ms up to 8 req/s, and the knee is
between 8 and 16 req/s. ITL p50 is 83 ms at 2 req/s and 110 ms at 8 req/s,
against a 15.5 ms eager decode step for this model on this GPU. So about
70 ms of each inter-token gap is not decode kernel time. Candidates, to
measure next with the step profiler on the live server:
- chunked-prefill steps interleaved between decode steps;
- per-step host work in the scheduler and the asyncio streaming loop;
- detokenization or SSE flush batching more than one token per event.

Until this is found, CUDA graphs cannot move end-to-end ITL much. They cut a
15 ms part of a ~85 ms gap.
