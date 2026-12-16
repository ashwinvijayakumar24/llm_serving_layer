# Multi-GPU, fleet and agent serving: what was built and what it showed

This is the write-up of the second stage of this project. The first stage
([full results](SINGLE_GPU_RESULTS.md)) built a single-GPU serving system for Llama 3.2 1B: a
paged KV cache, continuous batching, preemption, a radix prefix cache, and a
router in front of several replicas. It ended with a study against vLLM and
SGLang that found the system slower, mostly because of Python overhead, and
found three bugs in its own cache and preemption code.

The second stage asked four questions, one per phase:

1. **Tensor parallelism (Phase 1A).** When does splitting one model across GPUs
   help a serving system, and when does it hurt?
2. **Disaggregated prefill and decode (Phase 1B).** Does running prompt
   processing and token generation on separate GPUs pay off on PCIe hardware?
3. **Fleet (Phase 2).** Which routing policy keeps cache hits under load, and
   which autoscaling signal reacts in time without wasting GPUs?
4. **Agent traffic (Phase 3).** When an agent pauses for a tool call, should the
   server keep its KV cache on the GPU, move it to host memory, or drop it?

Phase 0 came first: it fixed bugs and refactored the engine so the other four
phases were possible. Each section below states the result first, then the
evidence, then its limits. Every number links to a `results/*/RESULTS.md` file
that names the Slurm job, the GPU, the commit and the raw data.

---

## Read this first: what the numbers are and are not

* **Hardware.** Georgia Tech's PACE Phoenix cluster: NVIDIA H200 (141 GB,
  NVLink between GPUs) and L40S (48 GB, PCIe only). The cost was $0.
* **Queue.** Every run used the free `embers` queue, which can preempt a job.
  The benchmark harness therefore marks every result "not publishable". The
  numbers are careful engineering measurements, not publication-grade
  benchmarks.
* **Repeats.** Most cells ran once. Where a cell was repeated, run-to-run spread
  was several percentage points (one autoscaler arm moved from 96% to 89%
  between identical runs), so small differences are not findings.
* **Model weights.** The 8B model is `unsloth/Llama-3.1-8B-Instruct`, an
  ungated re-upload of Meta's weights; the cluster's Hugging Face token was not
  approved for Meta's gated repository. Parity with Hugging Face transformers
  was 100% on greedy tokens.
* **Prompt sizes in older runs are mislabeled.** The load generator counted
  synthetic words as tokens, and each word is about 3 Llama tokens. Runs before
  the fix report prompt sizes about 3× too small.
  [`results/PROMPT_LENGTH_CORRECTION.md`](../results/PROMPT_LENGTH_CORRECTION.md)
  has the table. Newer runs use `--prompt-unit token` and are labeled
  correctly; this write-up gives real sizes.

---

## Phase 0: foundations

Phase 0 made the engine able to serve an 8B model on more than one GPU, and
measured where its time goes before anything was built on top.

**What changed.**

* **Cache and preemption bugs fixed.** With the prefix cache on, the scheduler
  used to preempt running requests while evictable cached blocks sat idle, and
  could fail a request with a false "outgrew the KV pool" error. The cache now
  yields to running work. A rerun of the affected workload cut cache-on
  preemptions by 2.5–3× and false failures to zero.
* **Scheduler and executor split.** The scheduler used to call the model
  directly. It now emits a plan (which blocks to copy, swap or fill, and which
  sequences to run) that an executor replays. That separation is what lets
  tensor parallelism replay the same plan on every GPU, and lets a decode
  server accept KV that arrived from another process.
* **8B support.** A sharded-checkpoint loader and model-size-independent
  sizing. Llama 3.1 8B matches Hugging Face transformers on 100% of greedy
  tokens ([`results/p03_model`](../results/p03_model/RESULTS.md)).
* **On-device sampling.** Temperature, top-k, top-p and per-request seeds, which
  the server previously accepted and ignored.

**Where the time goes** ([`results/p04_profile`](../results/p04_profile/RESULTS.md)).
On an H200, an eager 8B decode step at batch 1 takes 16.1 ms, but the GPU's
kernels account for only 6.9 ms of it. The GPU is idle 57% of the time, waiting
for Python to launch the next kernel. Such a step is called *launch-bound*. On
an L40S the same step is GPU-bound: kernels fill 93% of it. This one fact
predicts most of what follows.

**CUDA-graph decode** ([`results/p05_cuda_graph`](../results/p05_cuda_graph/RESULTS.md)).
A CUDA graph records a whole decode step once and replays it with a single
launch, removing the per-kernel Python overhead. Output stayed token-identical
(24 of 24 requests, 1B and 8B).

| 8B decode step, batch 1 | Eager | Graphs | Speedup |
|---|---|---|---|
| H200 (launch-bound) | 15.9 ms | 7.7 ms | 2.07× |
| L40S (GPU-bound) | 25.0 ms | 23.3 ms | 1.08× |

The same code gives a 2× speedup on one GPU and almost none on the other,
exactly as the profile predicted. Served at 2 req/s with a 50 ms inter-token
target, graphs raised the share of requests meeting the target from 14% to
94%.

The vLLM and SGLang comparison was rerun with graphs on (1B model, one H200, three
repeats, job 17215643). With one request at a time, output rose from 115 to 329
tokens/s, against 714 for vLLM and 748 for SGLang. At 64 concurrent requests the
gain was 1.5×, and waiting for the first token remained the main problem
([`results/xengine_graphs`](../results/xengine_graphs/RESULTS.md)).

---

## Phase 1A: tensor parallelism

**Result: tensor parallelism helps when it relieves a memory limit, and hurts
when it doesn't.** On L40S it kept the wait for the first token short at up to
three times the load, using four times the GPUs. On H200, without CUDA graphs, it
made an 8B model slower, because one H200 already holds the model easily.

*Tensor parallelism* (TP) splits each weight matrix across GPUs, so each GPU
does part of every layer. The GPUs then combine partial results with an
*all-reduce* (a collective operation where every GPU ends up with the sum) twice
per layer: 64 all-reduces per 8B decode step.

**Correctness.** TP=2 produces tokens identical to TP=1 for 3B and 8B
([`results/p1a_tp`](../results/p1a_tp/RESULTS.md)).

**On L40S** (4 GPUs over PCIe, job 17081960, ~1,580-token prompts), the highest
tested load that kept the median time to first token near or below 1 s moved from
4 req/s at TP=1 to 8 at TP=2 and 12 at TP=4. At 12 req/s the median wait was 56 s
on one GPU and 0.8 s on four. An L40S is limited by memory bandwidth for an 8B
model, so splitting the weights adds bandwidth and KV cache space.

That is a shorter queue, not more requests served within target. From 4 req/s up,
no configuration met the full SLO (1,000 ms to first token and 100 ms between
tokens) for any request, because the gap between tokens was too long in all of
them.

**On H200** (4 GPUs over NVLink, job 17140761, 512-token prompts, eager):

| | TP=1 | TP=2 | TP=4 |
|---|---|---|---|
| Time per output token, unloaded | 16.5 ms | 22.9 ms | 23.8 ms |
| Peak goodput (requests/s meeting the SLO) | 7.55 | 0.65 | 0.65 |

TP=4 is no faster than TP=2. If the step were limited by compute or memory,
splitting four ways would help; it doesn't, so the step is dominated by fixed
per-step costs (kernel launches, all-reduce latency and the plan broadcast)
that don't shrink with more GPUs. CUDA graphs cut the TP=2 step from 23.0 to
8.2 ms per token, which fits that diagnosis. With graphs, TP=2 on H200 served
about as many requests within target as one GPU (96% against 94% at 2 req/s, 62%
against 63% at 4), so the second GPU still bought no goodput.

**The hardest bug of the project was here.** Eager TP=2 on H200 froze for ten
minutes at a time. The chain of causes
([`results/p05_cuda_graph`](../results/p05_cuda_graph/RESULTS.md), jobs
17127052–17140760):

1. KV cache sizing filled each GPU, leaving about 0 MiB for memory that NCCL
   (the GPU communication library) and cuBLAS allocate outside PyTorch's
   tracking.
2. At a deterministic step, a matrix multiply failed on rank 0 with
   `CUBLAS_STATUS_EXECUTION_FAILED`.
3. The engine loop died, and the next incoming request restarted it. The new
   loop broadcast a new plan while rank 1 was still waiting in the old step's
   all-reduce, so both GPUs hung until NCCL's 10-minute timeout.
4. A later error overwrote the first one, hiding the real cause.

The fixes: a dead loop stays dead and reports its first error with a
traceback, requests to a dead replica get an immediate 503, and each TP rank
reserves 4 GB of headroom. Two later runs, including the first clean TP=4 run,
had no fatal step.

---

## Phase 1B: disaggregated prefill and decode

**Result: on two PCIe L40S GPUs, two ordinary servers beat a split
prefill/decode pair at every load from 1 req/s up, and tied it at 0.5.** That is the expected outcome for this
hardware, and the measurements show why.

*Prefill* processes the prompt in one compute-heavy pass; *decode* then
generates one token per step. Running them on separate GPUs (*disaggregation*)
stops long prompts from stalling other requests' token streams, at the cost of
moving the prompt's KV cache from the prefill GPU to the decode GPU. The prefill
server keeps the KV under a time-limited *lease* until decode has pulled it.

Setup ([`results/p1b_pd`](../results/p1b_pd/RESULTS.md)): 8B, 2×L40S,
2,048-token prompts, 128 output tokens, SLO 2,000 ms time to first token (TTFT)
and 150 ms inter-token latency, identical for every arm.

| Offered load (req/s) | Two ordinary servers | P/D, GPU-to-GPU copy (`pd_ipc`) |
|---|---|---|
| 0.5 | 100% | 100% |
| 1 | 100% | 86–89% |
| 2 | 91% | 34–35% |
| 3 | 55–70% | 0% |

(Share of requests meeting the SLO, across three runs.)

**Why P/D loses here.**

* At a 1:1 split, one GPU does all the decoding, so decode capacity halves.
* Each 2,048-token request's KV is 259 MB. It moves at 5.7 GB/s, which means
  the copy is staged rather than direct GPU-to-GPU, so each copy takes 46 ms.
* The copy runs inside the decode step, so every sequence on the decode GPU
  waits for it. Steps with a copy took 72–93 ms against 29 ms without.

P/D pays off when prefill interference is the bottleneck and the transfer is
cheap (NVLink, or a copy that overlaps decode). The follow-up that would test
this is an asynchronous copy on a side CUDA stream.

**Bugs found along the way.**

* **Decode starvation.** The decode server never reclaimed idle cached blocks
  before admitting transferred KV, so 1,141 leases expired. After the fix:
  zero.
* **Host-memory transport ran out of memory** (188 GB) because each request
  downloaded its 260 MB payload before the queue's byte budget was checked. It
  now sheds the request before downloading.
* **Failures were scored as successes.** When the decode server refused a
  request, the proxy ended the stream with a normal-looking finish, and the
  load generator counted 1,034 failed requests as completed. The proxy now
  ends with an error frame, and the load generator treats an in-band error as
  an error. Earlier colocated and `pd_ipc` results were unaffected (zero proxy
  errors).

**The host-memory transport (`pd_host`) was much slower,** for prefill and
decode on different machines. Handoffs take 38 s on average against 0.4 s for
`pd_ipc`. Sending 255 MB through Python's HTTP stack measures at about 0.4 GB/s,
which explains part of it.
A stage-by-stage timing run (job 17164653) found the rest. Each 259 MB
download took 8.6 s, about 15× slower than the same transfer in isolation, and
only four run at once. The transport therefore carries under 0.5 transfers per
second, so at any offered rate requests queue for about 36 s before their
download even starts. The likely cause is that both servers move HTTP bytes on
the same event loop that drives the GPU, so the bytes only move between engine
steps.

Moving the decode server's download onto a worker thread confirmed it (job
17171421). Each download fell from 8.6 s to 0.95 s, the 36 s queue vanished,
and the share of requests meeting the SLO at 0.5 req/s rose from 3% to 80%
(45% at 1 req/s, 12% at 2). That is still below `pd_ipc`, because HTTP and
serialization cost about 1.6 s per request, but it turns `pd_host` from
broken into a working transport. It is meant for prefill and decode on separate
machines, but has only been tested between two GPUs in one machine.

---

## Phase 2: fleet

Phase 2 put several replicas behind one router that also scales them. Running
Kubernetes with real GPUs would have meant renting them. This version cost
nothing: it runs the same routing and autoscaling code on PACE GPUs under Slurm, and shows the
Kubernetes mechanics on a laptop with mock replicas
([`results/p2_fleet`](../results/p2_fleet/RESULTS.md)).

### Routing: the right policy depends on the working set

**Result: routing policy only matters near saturation. There, hashing each shared
prompt prefix to one replica works best when the prefixes fit in about one
replica's cache, and on dedicated GPUs the hash needs a load bound to hold up.**

The *working-set ratio* is the total size of the distinct shared prefixes
divided by one replica's KV cache. Four 1B replicas shared one H200 (job
17082799). At 24 req/s:

| Ratio | Least outstanding | Prefix-greedy | Consistent hash | Load-scored |
|---|---|---|---|---|
| 1 | 17% | 6% | **99.5%** | 81% |
| 4 | 0% | 0% | 10% | **20%** |

* A router that ignores the cache makes every replica cache a random slice of
  the prefixes, so all of them miss.
* Greedily sending each prefix to the replica that has it piles popular
  prefixes onto one replica (6%).
* Hashing partitions the prefixes so each is cached exactly once.
* When the prefixes exceed the whole fleet's cache, avoiding queues matters
  more than cache hits.

**With a whole GPU per replica the spread disappears** (4×L40S, job
17158146). At the same loads, every policy met the SLO for at least 97.5% of
requests in every cell but one, so the H200 table is a result about a fleet
near saturation: four replicas sharing one GPU's compute. With headroom,
cache-aware routing only trims the tail (TTFT p99 at ratio 1: 177–198 ms
against 296 ms for the cache-blind router). The one cell that did strain,
ratio 8 at 24 req/s, showed the hash's weakness: an uneven partition of 43
prefixes overloaded a replica (86%), while the bounded-load hash, which spills
past a load limit, held 99.6%.

**Pushed to saturation on dedicated GPUs (48 req/s, job 17180155), the
bounded-load hash was the only policy that held:** 100% of requests met the SLO
at ratio 1, against 88% for the pure hash, 81% for the cache-blind router and
58% for greedy affinity. It keeps the partition's cache hits but sends a
request elsewhere once a replica is 25% above the average load. The load-scored
policy collapsed to 9%, the opposite of its H200 result; its default weights
likely let a replica with the prefix keep winning until its queue was about 16
requests longer than the others' (untested).

My default from these three sweeps is a hash partition with a load bound. It was
not best everywhere: on the shared H200 the pure hash beat it at ratio 1 (99.5%
against 89%), and each cell ran once.

### Autoscaling: count the requests you turn away

**Result: an autoscaler that watches queue depth is blind once replicas start
rejecting requests; adding the rejection rate to the signal fixes it.**

Real 1B replicas started and stopped as processes on one H200, under a load
profile of a compressed day (3,446 requests, SLO 1,000 ms TTFT, a rejected
request counts as a miss). Single values are from job 17158142, where all six
arms ran on one node on one day; a range covers that run and the earlier job
17082859:

| Signal | SLO attainment | Rejected | Served TTFT p99 | Replica-seconds |
|---|---|---|---|---|
| Always 1 replica | 77% | 798 | 219 ms | 540 |
| Always 4 replicas | 80% | 126 | 2,527 ms | 2,159 |
| Arrival rate | 89–96% | 31–41 | 1.4–3.3 s | 1,387 |
| Queue depth | 80–83% | 535–652 | ~1 s | 615–644 |
| **Queue depth + rejections** | **92%** | 260 | **834 ms** | 1,093 |

Each replica caps its waiting queue and rejects the overflow, so queue depth
plateaus near the target while hundreds of requests are refused. The queue
signal never went past three replicas (and in the first run scaled up only
once). Counting one rejection per second as one waiting
request halved rejections, and gave the best attainment at half the cost of
running four replicas all the time. The arrival-rate signal's own result moved
by 7 points between two identical runs, so only the larger gaps here are
reliable.

### Kubernetes mechanics on a laptop

The same autoscaler and controller code drives a Kubernetes Deployment of mock
replicas on a local `kind` cluster. Scale-up, drain-then-delete scale-down
(480 of 480 requests complete, no stream cut) and recovery from a deleted pod
all work. A killed replica process cuts the 7 streams that were on it: the
router cannot resume a stream whose tokens the client has already seen.

The mock replicas' timing is now fitted to a real replica
([job 17159263](../results/p2_fleet/RESULTS.md)). The fit found the mock's
prefill cost per token was already right (0.02 against a measured 0.0196 ms),
but it was missing a fixed cost of about 17.5 ms per request, which left its
TTFT 72% low on short prompts. With that term the mock is within 10–15%.

**What this variant does not show:** Kubernetes managing real GPUs, GPU node
autoscaling, and cold-start times of real GPU pods.

---

## Phase 3: agent traffic and KV retention

**Result: offloading an idle session's KV to host memory is the only policy
that holds up under memory pressure, and with CUDA graphs it matches vLLM and
SGLang on tail latency there. vLLM still completes about 40% more sessions,
because its engine is faster, not because it retains KV better.**

An agent session alternates between model turns and tool calls. Every turn
resends the whole history, and the metric that matters is *resume TTFT*: the
time to the first token of the turn after a tool returns. During the tool
wait, the server can:

* **DROP** the session's KV (it may survive in the prefix cache);
* **PIN** it on the GPU for a time limit;
* **OFFLOAD** it to host memory and restore it on return;
* or choose per session (**ADAPTIVE**), from the expected wait, the session's
  KV size and current memory pressure.

The workload ([`results/p3_agent`](../results/p3_agent/RESULTS.md)): 8B on one
H200, KV cache capped at 65,536 tokens, 4–10 turns per session, tool results of
200–4,000 words, tool waits with a median of 0.1 s, 2 s or 20 s. At 8
concurrent agents the cache never fills and every policy is equivalent. At 24
agents with 2 s waits, memory pressure binds:

| Engine and policy | Sessions | Meeting SLO | Resume TTFT p50 | Resume TTFT p99 |
|---|---|---|---|---|
| Ours, DROP, eager | 72 | 56 | 396 ms | 1,552 ms |
| Ours, OFFLOAD, eager | 65 | 57 | 224 ms | 1,756 ms |
| Ours, DROP, graphs | 93 | 59 | 411 ms | 1,361 ms |
| Ours, PIN 5 s, graphs | 86 | 65 | 374 ms | 1,340 ms |
| **Ours, OFFLOAD, graphs** | 99 | **99** | 144 ms | **422 ms** |
| **Ours, ADAPTIVE, graphs** | 100 | **100** | 151 ms | 563 ms |
| vLLM 0.31 | **140** | **140** | 129 ms | 557 ms |
| SGLang 0.5.21 | 135 | 135 | 138 ms | 572 ms |

**Findings.**

1. **OFFLOAD removes recomputation.** Under pressure it re-prefilled 21,712
   tokens against DROP's 976,608, a 45× reduction, at a cost of about 0.8 GB/s
   of host-to-GPU traffic. (That is one run of each. Three more OFFLOAD runs
   re-prefilled between 2,368 and 47,632 tokens.)
2. **PIN does not pay for itself with waits of 2 s or more.** Pinned blocks are
   memory other sessions can't use; a longer pin cut recomputation slightly but
   met the SLO for fewer sessions.
3. **ADAPTIVE does what its cost model says**: it pins when waits are short and
   memory is free, and offloads under pressure. In this regime it reduces to
   OFFLOAD.
4. **With CUDA graphs, OFFLOAD and ADAPTIVE keep every session inside the SLO**,
   matching vLLM and SGLang, with a lower or equal p99.
5. **vLLM completes 40% more sessions under pressure and resumes three times
   faster at light load** (79 ms against 230–250 ms). The gap is the same for
   every one of our policies, so it is engine speed. vLLM and SGLang prepare the
   next step while the GPU runs the current one, and schedule mixed
   prefill/decode batches more efficiently; this engine does neither yet.
6. **Session-aware routing across two replicas** (job 17083032): sending each
   session back to the replica that holds its KV cut recomputation 6–10×, and
   combining stickiness with load awareness met the SLO for 24% more sessions
   than a load-only router.

Caveat: the vLLM/SGLang job and our graph job ran at the same time on one node
(separate GPUs), so they may have competed for CPU.

---

## What the bugs taught

Several of the most useful results were bugs, found because a number looked
wrong:

| Bug | How it showed up | Lesson |
|---|---|---|
| Engine loop restarted after a fatal error | Two GPUs froze for 10 minutes | A crashed component must stay down and keep its first error |
| KV sizing left no memory for NCCL and cuBLAS | A cuBLAS failure at a fixed step | Size pools for memory you don't allocate yourself |
| Cache never yielded to running work | Preemptions with idle cache | The cache must give way to live requests |
| Failed requests scored as completed | P/D "beat" its own GPU-to-GPU version | Audit how the harness classifies each outcome |
| 255 MB transfers on the engine's event loop | 660 ms per token, then 8.6 s downloads | Bulk I/O must stay off the loop that drives the GPU |
| Word counts labeled as token counts | Prompts 3× larger than labeled | Measure the workload you actually sent |

---

## What is left

* **Asynchronous scheduling**: prepare step *n*+1 on the CPU while step *n* runs
  on the GPU. This is the clearest remaining gap to vLLM and SGLang, measured
  twice in this project.
* **Overlapped KV transfer** for P/D, on a side CUDA stream.
* **A non-HTTP host transport** for cross-machine P/D (shared memory or raw
  sockets).
* **Repeats** of the closest comparisons, on a non-preemptible queue.
* **Retune the load-scored router** and record per-replica request counts,
  to test why it collapsed on dedicated GPUs.
