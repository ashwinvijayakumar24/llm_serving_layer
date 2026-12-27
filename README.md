# LLM Serving Layer

[![CI](https://github.com/ashwinvijayakumar24/llm_serving_layer/actions/workflows/ci.yml/badge.svg)](https://github.com/ashwinvijayakumar24/llm_serving_layer/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

An LLM serving system for Llama models, built to learn how systems like vLLM and
SGLang work and where their speed comes from. It takes a model that can answer
one request at a time and makes it serve many: a paged KV cache, continuous
batching, preemption, prefix caching, CUDA-graph decoding, tensor parallelism,
and a router and autoscaler for a fleet of replicas. It also serves a small
vision-language model (SmolVLM2), with the image encoder as its own stage and
a cache of encoded images.

I benchmarked it on NVIDIA H200, H100 and L40S GPUs, including head-to-head
against vLLM 0.31 and SGLang 0.5.21. It is slower than both, and much of the work
here is finding out why.

**Short on time?** Read the [results](#results), then [the bugs](#bugs-worth-reading-about).
**Want the full story?** Read the [write-up](docs/WRITEUP.md) and the
[vision write-up](docs/vlm/WRITEUP.md).

## Results

Each row links to its evidence. Most second-stage numbers are single runs on a
free, preemptible cluster queue; see [limits](#limits).

| What I built | What it did | Evidence |
|---|---|---|
| Paged KV cache | 7.7× more concurrent sequences in the same GPU memory, at a mean length of 258 tokens (52× at 32 tokens, 1.4× at 1,420) | [S1](docs/SINGLE_GPU_RESULTS.md#concurrent-sequence-capacity--paged-vs-contiguous-s1) |
| Continuous batching | 1.8× the peak goodput of static batching in the same server | [S2](docs/SINGLE_GPU_RESULTS.md#continuous-batching--goodput-under-slo-s2) |
| Preemption (recompute or swap) | Output stays bit-identical when memory runs out | [S3](docs/SINGLE_GPU_RESULTS.md#preemption-under-memory-exhaustion-s3) |
| Radix prefix cache | 23% lower p99 time to first token with 27% of blocks reused | [S4](docs/SINGLE_GPU_RESULTS.md#radix-prefix-cache--ttft-s4) |
| CUDA-graph decoding | 2.07× faster 8B decode step on H200, with identical tokens; 2.9× the output of a full 1B server at one request | [p05](results/p05_cuda_graph/RESULTS.md), [comparison](results/xengine_graphs/RESULTS.md) |
| KV offload for agent tool calls | 99 of 99 agent sessions met the latency target under memory pressure, against 59 of 93 when KV is dropped | [p3_agent](results/p3_agent/RESULTS.md) |
| Load-bounded hash routing | 100% of requests met the target near saturation, against 81% for least-outstanding routing, when shared prefixes fit in one cache | [p2_fleet](results/p2_fleet/RESULTS.md) |
| Rejection-aware autoscaling | 92% of requests met the target, against 80% for four always-on replicas, using half the replica-time | [p2_fleet](results/p2_fleet/RESULTS.md) |

*Goodput* is the rate of requests that finish within a stated latency target.

### Agents: keeping the KV cache through a tool call

When an agent pauses to run a tool, the server can drop its KV cache, hold it on
the GPU, or move it to host memory. Under memory pressure, moving it keeps every
session on target. vLLM still finishes about 40% more sessions, because its
engine is faster.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/agent_sessions_dark.svg">
  <img alt="Agent sessions finished with every reply starting within 1 second. Ours: drop 59 of 93, pin 65 of 86, offload 99 of 99, adaptive 100 of 100. SGLang 135 of 135, vLLM 140 of 140." src="docs/figures/agent_sessions_light.svg">
</picture>

### Routing: keep cache hits, but cap the load

Sending each shared prompt prefix to one replica keeps its cache useful, until
that replica gets overloaded. Capping each replica's load fixes that. The chart
shows the case where the prefixes fit in one replica's cache. At four to eight
times that size, no policy served more than 21% within target at this load. With
spare capacity, the policies barely differ.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/routing_saturation_dark.svg">
  <img alt="Requests served within target at 48 requests per second. Bounded-load hash 100%, consistent hash 88%, least outstanding 81%, greedy prefix affinity 58%, load-scored 9%." src="docs/figures/routing_saturation_light.svg">
</picture>

### CUDA graphs: a 2× speedup that depends on the GPU

Profiling showed an H200 sitting idle for 57% of an 8B decode step, waiting for
Python. An L40S was idle for only 7%. So recording the step as a CUDA graph should
help the first far more than the second, and it did.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/cuda_graphs_dark.svg">
  <img alt="Time per decode step. H200: 15.9 ms eager, 7.7 ms with CUDA graphs. L40S: 25.0 ms eager, 23.3 ms with CUDA graphs." src="docs/figures/cuda_graphs_light.svg">
</picture>

### Against vLLM and SGLang

In a full server on the smaller 1B model, graphs raised output from 115 to 329
tokens/s with one request at a time. vLLM and SGLang are still well ahead. The gain
shrinks to 1.5× at 64 concurrent requests, where they also serve far more
([full comparison](results/xengine_graphs/RESULTS.md)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/engine_throughput_dark.svg">
  <img alt="Output tokens per second with one request at a time. Ours before graphs 115, ours with CUDA graphs 329, vLLM 714, SGLang 748." src="docs/figures/engine_throughput_light.svg">
</picture>

### Images: what a picture costs, and what caching it saves

The third stage serves SmolVLM2-2.2B, a small vision-language model, with the
image encoder as a separate stage in front of the language model. All numbers
are from one L40S ([write-up](docs/vlm/WRITEUP.md),
[tables](results/vlm/SUMMARY.md)).

| Question | Result |
|---|---|
| What does one photo cost? | Time to first token goes from 18 ms to 148 ms: 21 ms preprocessing, 74 ms encoding, 51 ms prefill of 1,100 prompt positions |
| What do images do to text requests? | At 25% image requests, the worst gaps between tokens of text requests quadruple (31 to 123 ms) |
| What does an image cache save? | A repeated image starts 65% sooner (162 to 56 ms), in 4.3 MB per image |
| Image cache or prefix cache? | For repeated images with new questions, the image cache (53 against 141 ms). For chat follow-ups, the prefix cache with lazy encoding (33 ms) |
| Against vLLM 0.31? | The image path costs the same within 22%. vLLM generates tokens about 2.4 times faster |

The load experiments also found a defect: the encoder had no limit tied to the
language model, so under overload it filled the GPU with encoded images until
the engine died. The fix and its test are in the write-up.

### What did not work

- **It is still slower than vLLM and SGLang**, at every load tested. Switching off
  vLLM's features one at a time showed that CUDA graphs and compiled kernels
  explained most of the original gap
  ([study](docs/SINGLE_GPU_RESULTS.md#cross-engine-study--vs-vllm-and-sglang)).
  Both engines also plan the next step while the GPU runs the current one, which
  this system does not do.
- **Tensor parallelism did not pay off for an 8B model.** On H200 without CUDA
  graphs, peak goodput fell from 7.55 to 0.65 requests/s. On L40S, four GPUs kept
  the queue short at three times the load, but no setup met the full latency
  target at 4 requests/s or more ([p1a_tp](results/p1a_tp/RESULTS.md)).
- **Splitting prefill and decode across two L40S GPUs lost** to two ordinary
  servers at every load from 1 request/s up ([p1b_pd](results/p1b_pd/RESULTS.md)).
- **My first routing policy lost to a simple baseline**, by 23% of goodput on the
  workload I had predicted would suit it best
  ([S5](docs/SINGLE_GPU_RESULTS.md#prefix-aware-routing--not-earned-s5)).

## Bugs worth reading about

- **Two GPUs that froze for ten minutes.** The KV cache left no memory for NCCL and
  cuBLAS, one GPU failed, and the next request restarted the engine loop while the
  other GPU was still waiting. Finding it took per-rank heartbeats and several
  wrong hypotheses, all recorded
  ([investigation](results/p05_cuda_graph/RESULTS.md#job-17127052-root-cause-found--the-engine-loop-was-restarted-after-a-fatal-step)).
- **A cache that starved running requests.** Comparing against vLLM exposed
  thousands of needless preemptions. The fix cut them 2.5–3× and took failed
  requests to zero ([rerun](results/xengine_postfix/RESULTS.md)).
- **A transfer 15× slower than it should have been.** KV downloads shared an event
  loop with the GPU work, so bytes moved only between steps. A worker thread cut
  each download from 8.6 s to 0.95 s
  ([p1b_pd](results/p1b_pd/RESULTS.md#where-a-pd_host-handoff-spends-its-time-job-17164653-commit-46d4063)).
- **A benchmark that counted failures as successes.** 1,034 failed requests were
  scored as completed until the numbers looked too good
  ([write-up](docs/WRITEUP.md#what-the-bugs-taught)).

## Architecture

```mermaid
flowchart TD
    C[Clients, OpenAI-style API] --> R[Router<br/>prefix- and load-aware, health, failover]
    A[Autoscaler<br/>process or Kubernetes] -. adds and drains .-> R
    R --> S1[Replica 1]
    R --> S2[Replica N]
    subgraph one[Inside a replica]
      H[HTTP server<br/>streaming, admission control] --> Q[Scheduler<br/>continuous batching, preemption, KV retention]
      Q --> K[KV cache<br/>block allocator, radix prefix tree, host offload]
      Q -- step plan --> E[Executor<br/>1 to 4 GPUs, CUDA graphs]
      E --> M[Llama model<br/>FlashInfer or PyTorch attention]
    end
    S1 -.- H
```

The scheduler decides what each step does and hands the executor a plan. That
split is what lets several GPUs replay the same step, and lets a decode server
accept KV computed on another GPU.

**What is built here and what is not.** The scheduler, allocator, prefix cache, router,
fleet, tensor parallelism, KV transfer and benchmark harness are in this repo. The
fast attention kernels come from [FlashInfer](https://github.com/flashinfer-ai/flashinfer),
checked against a plain PyTorch version here. The base model code is my
[`llm_inference_engine`](https://github.com/ashwinvijayakumar24/llm_inference_engine),
pinned as a submodule.

| Path | Contents |
|---|---|
| [`serving/scheduler`](serving/scheduler), [`memory`](serving/memory), [`cache`](serving/cache) | Batching, preemption, retention, block allocator, radix tree |
| [`serving/executor`](serving/executor), [`parallel`](serving/parallel), [`backends`](serving/backends) | Step execution, CUDA graphs, tensor parallelism, attention backends |
| [`serving/server`](serving/server), [`router`](serving/router), [`fleet`](serving/fleet), [`pd`](serving/pd) | HTTP server, routing, autoscaling, prefill/decode split |
| [`serving/multimodal`](serving/multimodal), [`scheduler/encode_stage.py`](serving/scheduler/encode_stage.py) | Image tiling and preprocessing, content-derived ids, encoded-image cache, the encode stage |
| [`bench`](bench) | Load generators, agent and image workloads, vLLM/SGLang harness |
| [`results`](results) | Raw benchmark data and findings |
| [`deploy`](deploy), [`scripts`](scripts) | Kubernetes manifests, Slurm jobs, figures |

## Try it

No GPU or model weights are needed for the tests or the fleet demo.

```bash
git clone --depth 1 --recurse-submodules https://github.com/ashwinvijayakumar24/llm_serving_layer.git
cd llm_serving_layer
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e vendor/llm_inference_engine
pip install -e ".[dev,bench]"

pytest -m "not gpu"                                  # about 1,500 tests, 2 minutes
python scripts/fleet_smoke.py --out /tmp/fleet.json  # 3 minutes
```

The demo starts the real router and autoscaler with simulated replicas, sends
1,600 streaming requests, and shows the fleet grow from 1 to 4 replicas and shrink
back without cutting a stream. `scripts/kind_up.sh` runs the same code on a local
Kubernetes cluster (needs Docker, kind and kubectl).

To serve a real model you need an NVIDIA GPU and Llama weights:

```bash
pip install -e ".[flashinfer]"
LLM_WEIGHTS_PATH=/path/to/Llama-3.2-1B-Instruct \
  uvicorn serving.server.app:build_default_app --factory --port 8000
```

For images, install the `vlm` extra and point the same command at SmolVLM2
weights. Requests then accept OpenAI-style `image_url` parts
([settings](docs/vlm/RUNBOOK.md#server-settings-for-images)).

```bash
pip install -e ".[flashinfer,vlm]"
LLM_WEIGHTS_PATH=/path/to/SmolVLM2-2.2B-Instruct \
  uvicorn serving.server.app:build_default_app --factory --port 8000
```

## Testing

About 1,500 tests run on CPU in CI. Another 110 need a GPU and check that batching,
preemption, caching, CUDA graphs, tensor parallelism and the image caches do not
change the model's output. GPU jobs set `REQUIRE_GPU=1`, which makes a missing GPU a failure, because
an early run skipped every test and still reported success.

## Limits

- Second-stage results ran on a free queue that can preempt jobs, mostly once per
  setting. One setting moved by 7 points between identical runs, so small
  differences are not findings.
- The 8B weights are an ungated mirror of Meta's, not a direct download.
- Older runs labeled prompt lengths about 3× too short. The
  [correction](results/PROMPT_LENGTH_CORRECTION.md) lists which.
- Kubernetes was tested with simulated replicas only, not with GPUs.
- Vision results are single runs on one L40S; sustainable rates are ranges on a
  coarse grid.
- It supports Llama models and SmolVLM2 only and is not meant for production use.

## Documentation

| Document | What it covers |
|---|---|
| [Write-up](docs/WRITEUP.md) | 8B, multi-GPU, fleet and agent work: results, causes, limits |
| [Vision write-up](docs/vlm/WRITEUP.md), [findings log](docs/vlm/FINDINGS.md), [runbook](docs/vlm/RUNBOOK.md) | Serving a vision-language model: image cost, caching, the comparison with vLLM, and every mishap |
| [Single-GPU results](docs/SINGLE_GPU_RESULTS.md) | Batching, caching, preemption, and the vLLM/SGLang study |
| [vLLM/SGLang benchmarks](docs/xengine/BENCHMARKS.md) | Every table, with source citations |
| [Architecture](docs/ARCHITECTURE.md), [decision log](docs/ADR.md) | Original design and 25 decisions with the alternatives |
| [Benchmark methodology](docs/BENCHMARK_METHODOLOGY.md), [risk register](docs/RISK_REGISTER.md) | How numbers are measured, and how they could be wrong |
| [Build log](docs/BUILD_LOG.md) | How the first stage went, including what broke |
| [Upstream issues](bench/oss-pr-candidates.md) | Problems found in vLLM and SGLang, rechecked on their latest releases |

## License

[MIT](LICENSE)
