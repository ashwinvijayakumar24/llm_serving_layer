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
- L40S numbers are pending (job 17082043). On L40S, 8B is GPU-bound (results/p04_profile), so the 8B gain there should be small.
