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

## Measurement correction

The first version of the profiler reported `host_fraction = 1 − gpu_event_ms / step_ms`. CUDA events that bracket the forward pass also count the gaps where the GPU sits idle waiting for the next kernel launch. When a step is launch-bound, that makes the GPU look busy, which hides exactly the overhead the profile is for. In this run it reported 5% for 1B at batch 1, when the real figure is closer to 65%.

The profiler now sums actual kernel durations with `torch.profiler` (`kernel_ms`) and reports `host_fraction = 1 − kernel_ms / step_ms`. It also flags `launch_bound` when launch time is at least 90% of event time. Run 2 uses the corrected profiler.
