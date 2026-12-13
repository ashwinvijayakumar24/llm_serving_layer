# Phase 0.4 — decode step-time profile

**Run 1:** job 17081509, PACE `gpu-l40s`, QOS `embers`, 1× L40S (48 GB, PCIe), code `9aafba2`.
**Setup:** steady decode at context 1024, batch 1/8/32/64, through the real scheduler and executor.
**Artifacts:** `profile_weights_NVIDIA_L40S.json` (Llama 3.2 1B), `profile_Llama-3.1-8B-Instruct_NVIDIA_L40S.json`, `profile_step_17081509.log`.

## What the numbers say

Medians, FlashInfer backend, milliseconds per decode step:

| Model | Batch | Step | Launch (`fwd_cpu`) | GPU (event) | Batch assembly | Tokens/s |
|---|---|---|---|---|---|---|
| 1B | 1 | 9.6 | 8.4 | 9.1 | 0.37 | 104 |
| 1B | 64 | 14.2 | 8.8 | 10.2 | 3.6 | 4,494 |
| 8B | 1 | 25.0 | 15.3 | 24.5 | 0.36 | 40 |
| 8B | 64 | 45.6 | 16.0 | 41.7 | 3.4 | 1,405 |

**1B is launch-bound at every batch size.** Python takes as long to launch the forward pass (8.4 ms) as the event-timed "GPU" interval. The GPU is waiting on the host, not the other way round. The memory floor for a 1B decode step (2.5 GB of weights at the L40S's 864 GB/s) is about 3 ms, so roughly two-thirds of each step is launch overhead.

**8B on L40S is GPU-bound.** Launching takes about 15 ms while the GPU takes 24–42 ms, and the memory floor is about 18.6 ms (16 GB at 864 GB/s). CUDA graphs would recover little here.

**8B on H100/H200 should flip to launch-bound.** There, the same 16 GB reads in about 5 ms (H100: 3.35 TB/s), which is well under the ~15 ms the host needs to launch the step. Whether CUDA graphs are worth building therefore depends on the GPU, and the H200 run below checks this prediction.

**Batch assembly grows with batch size:** 0.37 ms → 3.6 ms from batch 1 to 64. That is pure Python building per-token slot lists, about 8% of an 8B step at batch 64. It is a cheaper fix than CUDA graphs: vectorise `build_batch_meta`.

PagedTorch (the reference backend) is GPU-bound everywhere: its attention is plain PyTorch and scales with batch. It is a correctness reference, not a performance arm.

## Run 2 — H200: 8B is launch-bound too

**Job:** 17081725, PACE `gpu-h200`, QOS `embers`, 1× H200 (141 GB, HBM3e 4.8 TB/s), code `44bfac0`.
This run still used the event-based metric (see the correction below). The launch-bound signal is visible directly, because launch time ≈ event time.

| Model | Batch | Step (ms) | Launch (ms) | GPU event (ms) | Batch assembly (ms) | Tokens/s |
|---|---|---|---|---|---|---|
| 1B | 1 | 8.4 | 7.8 | 7.9 | 0.36 | 119 |
| 1B | 64 | 12.1 | 8.1 | 8.1 | 3.55 | 5,281 |
| 8B | 1 | 16.1 | 15.4 | 15.6 | 0.38 | 62 |
| 8B | 64 | 19.8 | 15.5 | 15.8 | 3.56 | 3,226 |

The prediction from run 1 holds. On H200, an 8B decode step costs the same ~15.5 ms at batch 1 and at batch 64: that is the time Python needs to launch the step's kernels. The memory floor is 16 GB ÷ 4.8 TB/s ≈ 3.3 ms, so about 80% of a batch-1 step is the GPU waiting for the host.

The H200 is barely faster than the L40S at batch 1 (62 vs 40 tokens/s), even though it has 5.5× the memory bandwidth. The hardware advantage is hidden behind launch overhead.

**Decision for 0.5:** build CUDA-graph decode. It is the largest single lever left on the fast GPUs, and the H200 numbers above are its baseline. Vectorising batch assembly (3.6 ms at batch 64, 18% of the H200 step) is the second lever, and it is cheaper.

## Measurement correction

The first version of the profiler reported `host_fraction = 1 − gpu_event_ms / step_ms`. CUDA events that bracket the forward pass also count the gaps where the GPU sits idle waiting for the next kernel launch. When a step is launch-bound, that makes the GPU look busy, which hides exactly the overhead the profile is for. In this run it reported 5% for 1B at batch 1, when the real figure is closer to 65%.

The profiler now sums actual kernel durations with `torch.profiler` (`kernel_ms`) and reports `host_fraction = 1 − kernel_ms / step_ms`. It also flags `launch_bound` when launch time is at least 90% of event time. The corrected profiler landed in commit `76dcd9d` (it was meant for `44bfac0` but the edit was skipped there). Runs 3 and later use it.

## Run 3 — H200 with the corrected profiler (true kernel time)

**Job:** 17081961, 1× H200, code `76dcd9d`. Artifacts: `*_H200_run3.json`, `profile_step_17081961.log`.

| Model | Batch | Step (ms) | Kernel time (ms) | GPU idle share |
|---|---|---|---|---|
| 1B | 1 | 8.4 | 2.2 | 74% |
| 1B | 64 | 15.4 | 2.9 | 81% |
| 8B | 1 | 16.1 | 6.9 | 57% |
| 8B | 64 | 25.9 | 8.8 | 66% |

This confirms the run-2 reading with a direct measurement: on H200 the GPU is idle for most of every decode step. Run 3's batch-64 step times are higher than run 2's (25.9 vs 19.8 ms for 8B). It ran on a different node, and run-to-run variance in host speed is exactly what a launch-bound step is sensitive to. CUDA-graph decode (results/p05_cuda_graph) removes most of the gap.

## Run 3 — L40S with the corrected profiler

**Job:** 17081965, 1× L40S, code `76dcd9d`. Artifacts: `*_L40S_run3.json`, `profile_step_17081965.log`. (Job 17081746, the first attempt, landed on a V100 because the GPU type was not specified, and failed with "no kernel image is available". All sbatch files now request typed GPUs.)

| Model | Batch | Step (ms) | Kernel time (ms) | GPU idle share |
|---|---|---|---|---|
| 1B | 1 | 9.1 | 4.7 | 48% |
| 1B | 64 | 17.1 | 6.5 | 62% |
| 8B | 1 | 25.1 | 23.2 | 7% |
| 8B | 64 | 46.7 | 30.1 | 36% |

This confirms the earlier L40S reading with a direct measurement: 8B on L40S is GPU-bound at small batch. At batch 64, though, a third of the step is host time (metadata for 64 sequences), so host-side work starts to matter even on the slower GPU.
