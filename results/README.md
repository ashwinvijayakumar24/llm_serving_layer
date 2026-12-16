# Results

Raw benchmark artifacts, committed on purpose so that every published number can
be traced to a file. Start with the `RESULTS.md` in each folder: it states the
finding, the Slurm job, the GPU and the caveats.

## Second stage: 8B, multi-GPU, fleet, agents

Summarized in [docs/WRITEUP.md](../docs/WRITEUP.md). These ran on PACE's free
`embers` queue, which can preempt a job, and most cells ran once. The harness
stamps them "not publishable" for that reason. Read them as engineering
measurements.

| Folder | What it measures |
|---|---|
| [p02_executor_split](p02_executor_split/RESULTS.md) | The scheduler/executor refactor changes no output |
| [p03_model](p03_model/RESULTS.md) | 3B and 8B token parity with Hugging Face |
| [p04_profile](p04_profile/RESULTS.md) | Where each decode step spends its time |
| [p05_cuda_graph](p05_cuda_graph/RESULTS.md) | CUDA-graph decode, and the two-GPU freeze investigation |
| [p1a_tp](p1a_tp/RESULTS.md) | Tensor parallelism on H200 and L40S |
| [p1b_pd](p1b_pd/RESULTS.md) | Prefill and decode on separate GPUs |
| [p2_fleet](p2_fleet/RESULTS.md) | Routing, autoscaling, the Kubernetes demo, the mock-replica fit |
| [p3_agent](p3_agent/RESULTS.md) | KV retention for agent tool calls, against vLLM and SGLang |
| [xengine_graphs](xengine_graphs/RESULTS.md) | The vLLM/SGLang comparison rerun with CUDA graphs, three repeats |
| [xengine_postfix](xengine_postfix/RESULTS.md) | The memory-pressure workload rerun after the cache fix |

## First stage: single GPU, Llama 3.2 1B

Summarized in [docs/SINGLE_GPU_RESULTS.md](../docs/SINGLE_GPU_RESULTS.md). The
benchmark artifacts ran on the charged `inferno` queue.

| Folder | What it measures |
|---|---|
| [p0](p0/RESULTS.md) | GPU correctness oracle for the engine |
| [p1](p1/RESULTS.md) | Paged KV capacity against contiguous allocation |
| [p2](p2/RESULTS.md) | Continuous against static batching |
| [p3](p3/RESULTS.md) | Preemption correctness and cost |
| [p4](p4/RESULTS.md), [p4_clean](p4_clean/RESULTS.md), [p4_prov](p4_prov/RESULTS.md) | Radix prefix cache: first attempt, valid rerun, rerun from a clean commit |
| [p5](p5/RESULTS.md), [p5_knee](p5_knee/RESULTS.md), [p5_blend](p5_blend/RESULTS.md) | Prefix-aware routing across four H200s |
| `xengine/`, `xengine_w4_v1/`, `xengine_pilot/` | The vLLM/SGLang study ([write-up](../docs/xengine/BENCHMARKS.md)), a superseded run and a pilot |

## What is in an artifact

Files written by the main harness (`serving/metrics/artifact.py`) carry raw
per-request samples rather than pre-computed percentiles, the run config and
seed, the realized workload, the git commit, and the Slurm job, node and queue.
CI tests that schema code. Agent, autoscaler and server-health files come from
separate drivers and have no such block; their `RESULTS.md` names the job and
commit instead.

**Commit IDs:** the history was rewritten on 2026-12-15 to edit commit messages and
remove private notes from old docs. Code and results did not change. Artifacts
keep the commit ID recorded when they ran; look up its current ID in
[COMMIT_MAP.tsv](COMMIT_MAP.tsv).

**Known labeling error:** older synthetic prompts were sized in words but labeled
as tokens, so their real length is about 3× the label. See
[PROMPT_LENGTH_CORRECTION.md](PROMPT_LENGTH_CORRECTION.md).
