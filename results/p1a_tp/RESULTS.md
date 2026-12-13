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

- Capture the TP decode step in a CUDA graph. NCCL collectives can be captured, which would remove most of the 5 ms. This is the expected fix, and it needs a re-measurement.
- The served throughput comparison (TP 1, 2 and 4 on NVLink, and on L40S over PCIe) is jobs 17081615 and 17081960, both queued.
