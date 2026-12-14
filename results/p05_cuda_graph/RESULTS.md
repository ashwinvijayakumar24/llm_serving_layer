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

## Serving benchmark with graphs (H200, job 17099904)

The rerun with graph headroom in the KV sizing captured cleanly, and both
arms ran on the same node. Same workload and SLO as above (50 ms ITL).

| Rate (req/s) | Eager attainment | Graphs attainment | Eager ITL p50 / p99 | Graphs ITL p50 / p99 | Eager TTFT p50 | Graphs TTFT p50 |
|---|---|---|---|---|---|---|
| 2 | 14.1% | **93.5%** | 83.0 / 251 ms | **38.3 / 121 ms** | 179 ms | 119 ms |
| 4 | 0% | **62.8%** | 87.7 / 268 ms | **43.2 / 166 ms** | 163 ms | 100 ms |
| 8 | 0% | 0.5% | 112.5 / 378 ms | 70.9 / 337 ms | 272 ms | 137 ms |
| 16 | 0% | 0% | 125.8 / 428 ms | 99.7 / 387 ms | 25.0 s | 9.0 s |
| 24+ | 0% | 0% | ~160 ms | ~160 ms | >80 s | >80 s |

**Correction.** The previous section said graphs "cannot move end-to-end ITL
much" because they only shorten a 15 ms part of an ~85 ms gap. That was wrong.
At 2 req/s, median ITL fell by 45 ms, from 83 to 38 ms. Yet graphs shorten
one decode step by only ~8 ms (15.5 → 7.4 ms, `cuda_graph_*_H200.json`).
So each streamed token must span about five engine steps, and every one of
them is a launch-bound step that graphs speed up. Some of those steps are
chunked-prefill steps for other requests (eager in both arms). The rest are
decode steps of other requests between this request's tokens. The 83 ms was
not fixed overhead; it scaled with step time.

**What graphs buy as a serving result:** the load at which a 50 ms ITL SLO
can still be met moves from below 2 req/s (eager meets it for 14% of
requests even at 2) to about 4 req/s (63%). TTFT also drops by about a third
at low load. Above 8 req/s the server is prefill-bound and both arms
converge; graphs do not touch prefill.

**Still open.** ITL p50 is 38 ms against a 7.4 ms graph step, so a token
still waits about five steps. Measuring the step mix per token (how many
prefill-chunk steps sit between two tokens of one request) is the next
profile. A smaller prefill chunk, or a decode-priority step mix, are the
levers it would point to.

## Served at tp=2 on 2×H200 (job 17106105, `serving_tp2/`) — eager arm HUNG

Same sweep as above (512 in / 256 out, SLO 1,000 ms TTFT / 50 ms ITL), with
`SERVING_TP=2`.

| Rate (req/s) | Graphs attainment | Graphs TTFT p50 / p99 | Eager |
|---|---|---|---|
| 2 | 93.5% (92/92 completed) | 128 / 365 ms | hung |
| 4 | 64.4% (180/180) | 109 / 650 ms | hung |
| 8 | 0.5% (368/370) | 140 / 1,326 ms | hung |
| 16 | 0% (732/741) | 7.5 / 27.5 s | hung |

**The graphs arm served correctly.** Every request at 2 and 4 req/s
completed. Attainment is about the same as one H200 with graphs (93.5% and
62.8%), so at this load tp=2 adds no served capacity for the 8B model. The
step-time gain in the gate (7.4 → 6.75 ms) is too small to show here.

**The eager arm deadlocked at the first open-loop rate.** Rank 1 sat in a
decode all-reduce (154 tokens × 4,096) for the full 600 s NCCL timeout.
Rank 0 had issued one fewer collective and left no Python traceback. So the
two ranks ran different numbers of forward passes. The earlier eager TP
serving run on L40S (job 17081960) did not hit this, so the trigger is not
yet known. Until it is found, the eager tp=2 serving numbers are missing,
and eager TP serving must be treated as unreliable.

**More evidence (job 17081615, 4×H200, commit c348f23).** The older TP
serving benchmark, from before any graph or trace code existed, froze the
same way at tp=2: every request at 2 and 4 req/s timed out. So the freeze
is not caused by the recent changes. The earlier tp=2/tp=4 eager serving
run on L40S (job 17081960) completed, so the trigger may be specific to
the H200 nodes. The saved `/health` of the job 17106105 server shows rank 0
was blocked, not crashed: 32 running and 1,024 waiting requests, and its
only error ("gloo connection closed by peer") came after rank 1 was killed
by the 600 s NCCL timeout. Job 17119079 re-runs it with a step watchdog
that dumps every thread's stack after 60 s.

**Where it was stuck (job 17119079, `serving_tp2/server_cg_eager_17119079.log`).**
The watchdog dumped rank 0's stack four times, a minute apart, always at
the same line: `TPExecutor._broadcast` → `broadcast_object_list` → gloo
`broadcast`. Rank 0 was sending a step plan over the gloo control group,
while rank 1 waited in an NCCL all-reduce. The gloo connection ran over the
node's network address (172.27.150.137 in the 17106105 error), not over
loopback, although both ranks are on one node. The likely cause is a
stalled TCP send on that interface, and that would also explain why only
the H200 nodes are affected. **Fix:** single-node TP now pins gloo to the
loopback interface (`GLOO_SOCKET_IFNAME=lo`, or `lo0` on macOS). Whether
that cures it is tested by the next run. If it does not, the fallback is to
move the plan broadcast onto NCCL, so that plans and all-reduces share one
ordered channel.

**Loopback did not fix it (job 17123737).** With gloo on `lo`, the eager
arm froze again in the same place (11 watchdog dumps, all in the gloo plan
broadcast), and the graphs arm again served normally: 92/92 and 180/180
completed at 2 and 4 req/s, p50 TTFT 130 and 112 ms. So the interface was
not the cause. Next diagnostic: a heartbeat on BOTH ranks that records the
phase (recv / run / broadcast / sample) and the plan step, and dumps each
rank's stack and all-reduce count when a phase stalls.

**Heartbeat result (job 17125877).** The two ranks disagree by exactly one
forward pass on plan step 2638:

| Rank | Phase held 62 s | All-reduces issued | Logit all-gathers |
|---|---|---|---|
| 0 | broadcasting plan 2639 | 168,128 = 64 × 2,627 | 2,627 |
| 1 | running plan 2638 (layer 0 FFN) | 168,129 = 64 × 2,627 + 1 | 2,627 |

There is no exception and no retry on rank 0, and `Scheduler.step` is the
only caller of `execute`. So rank 0 cannot have skipped a forward for a plan
that contained sequences. The explanation that fits every number is that
rank 1 ran plan 2638 twice. Its loop reuses one `box` list for every
receive, so a receive that left `box[0]` unchanged would re-run the old
plan. That would start a forward rank 0 never matches, while rank 0 waits
to send plan 2639. **Next run:** each rank keeps its last 8 plans (step,
number of sequences, all-reduce count) and prints them on a stall, and the
worker refuses any plan whose step it has already run, with a loud log
line. That both proves and prevents the duplicate.

### Job 17127052: root cause found — the engine loop was restarted after a fatal step

The duplicate-plan guard never fired (zero "got plan step ... again" lines), so
gloo was not redelivering plans. The heartbeat history from this run is what
cracked it:

| | phase / step held | all-reduces done | last completed plan |
|---|---|---|---|
| rank 0 | broadcast, plan **2640** | 168192 (= 64 × 2628) | 2638 |
| rank 1 | run, plan **2639** (layer 0) | 168193 | 2638 |

Rank 0 broadcast plan 2639 but never ran a single collective for it, then
started broadcasting 2640. Rank 1 ran 2639 and waited in its first all-reduce.
The health file finished the story: the scheduler's step counter reached 3077
while the engine loop counted only 2638 successful steps, and `last_error` was a
gloo "connection closed by peer" from 600 s later (when NCCL's timeout killed
rank 1).

What happened:

1. Plan 2639 raised an exception on rank 0 after the broadcast and before the
   first all-reduce. The engine loop recorded it, marked the replica unhealthy
   and stopped, as designed.
2. The next HTTP request called `SchedulerLoop.ensure_started()`, which sees a
   finished task and **starts a new loop**. Under tp=1 that only re-runs a broken
   replica; under TP it broadcasts plan 2640 to a worker still inside 2639's
   all-reduce, and both ranks wait forever. That is the "freeze".
3. Every later failure overwrote `last_error`, so the first exception was lost.

This is why the freeze always appeared around step ~2640 at 4 req/s: it is the
point where some exception fires on rank 0, not a communication fault. The
loopback and duplicate-guard changes were chasing the symptom.

Fix (commit after 844c89b):

* `ensure_started()` does nothing once `fatal_kind` is set: a stopped loop stays
  stopped.
* Requests to a stopped replica get an immediate 503 (so the router quarantines
  it) instead of being queued with nothing to step them.
* The fatal path prints the full traceback and keeps the **first** error.
* Tests: `test_a_fatal_loop_is_not_restarted_and_keeps_its_first_error`,
  `test_requests_to_a_stopped_replica_get_503_not_a_hang`.

Still open: what the rank-0 exception at plan ~2639 actually is. The re-run
prints its traceback.

### Job 17132269 (commit 8a47b3c): the original exception, finally

With the loop no longer restarted, the replica stopped cleanly (every request
got an error instead of a hang) and printed the first error:

```
[engine] fatal step error at step 2637: RuntimeError: CUDA error:
CUBLAS_STATUS_EXECUTION_FAILED when calling cublasGemmEx(...)
  tp.py:214 run -> llama.py:86 forward_varlen -> components_gpu.py:140
  gqa_attention_gpu -> q = linear(x, q_w)
```

So rank 0 fails on the **first GEMM of plan 2638** (the Q projection of layer
0), and the CUDA guard's device sync after plan 2637 had found no error. This
run died at 2 req/s; the earlier ones died at 4 req/s; all at step 2638–2639.
A failure pinned to a step count rather than a load points at something that
accumulates per step. Leading hypothesis: device memory leaking outside the
PyTorch caching allocator (the KV pool is sized to leave little headroom, and a
kernel launch that cannot get memory surfaces as a cuBLAS execution failure).

Next run logs `torch.cuda.mem_get_info()` per rank every 250 steps
(`SERVING_TP_MEMLOG_EVERY`) and adds 4 GB of headroom. A leak shows as falling
free memory, and the extra headroom should move the failure later.

### Job 17139673: not a leak — the replica was sized with no room to spare. FIXED

Same workload, plus `SERVING_EXTRA_HEADROOM_GB=4` and a free-memory log every
250 steps on both ranks:

* Free device memory sat at 4095 MiB at step 250 and 4089 MiB at step 11750:
  6 MiB over 11,500 steps. **No leak.**
* The run went 4.4× past the old failure point. Rates 2 and 4 completed every
  request (92/92, 180/180); rate 8 had 2 errors out of 370.
* KV pool: 128,896 blocks (was 132,992), about 3% smaller.

So with default sizing, an eager tp=2 rank ran with essentially zero free
device memory. Tensor parallelism uses memory the caching allocator does not
manage (NCCL communicator buffers, cuBLAS workspace per stream), and the
sizing never counted it. The fixed seed replays the same batches in the same
order, so the step whose GEMM needed a little extra always came at ~2638. The
graphs arm never hit it because its decode steps replay pre-captured graphs
with their memory already reserved.

Fix: `SERVING_TP_HEADROOM_GB` (default 4) is added to the activation headroom
whenever tp > 1.

The investigation found four things, and only the last was the real cause:

1. the gloo loopback pin (no effect);
2. the duplicate-plan guard (never fired);
3. the engine-loop restart bug (real, and it turned a clean failure into a
   10-minute freeze);
4. the missing TP headroom (the root cause).

## Served at tp=2 on 2×H200, full sweep (job 17140760, commit 1c447b1)

The first complete tp=2 serving sweep, with the TP headroom fix. Both arms ran
all seven rates; no freeze, no fatal step. Same workload as the tp=1 table
above: 512 synthetic **words** (≈1,580 real tokens, see
`results/PROMPT_LENGTH_CORRECTION.md`), 256 output tokens, SLO TTFT < 1 s and
p95 per-request ITL < 50 ms. Data: `serving_tp2/NVIDIA_H200/run_17140760/`.

| Rate | tp2 eager attainment | tp2 graphs attainment | tp2 graphs goodput | tp2 eager / graphs TTFT p50 | tp1 graphs attainment (17099904) |
|---|---|---|---|---|---|
| 2 | 0% | **96%** | 1.96 req/s | 210 / 125 ms | 93.5% |
| 4 | 0% | **62%** | 2.49 req/s | 215 / 110 ms | 62.8% |
| 8 | 0% | 1% | 0.04 | 2.6 s / 143 ms | 0.5% |
| 16 | 0% | 0% | 0 | 40.5 s / 7.6 s | 0% (9.0 s) |

What it shows:

* **Eager tp=2 misses every request on ITL, even at 2 req/s.** All 92 misses
  at rate 2 are `tpot`. Unloaded eager tp=2 decode is 23.0 ms per token
  against 15.3 ms at tp=1 (the graph gate measured 21.7 vs 15.3 ms): on an 8B
  model at small batch, the 65 collectives per step cost more than halving the
  matmuls saves. Interleaved prefill steps then push each request's p95 gap
  over 50 ms.
* **Graphs make tp=2 viable**: unloaded TPOT falls from 23.0 to 8.2 ms, and
  attainment at 2 and 4 req/s matches tp=1 with graphs.
* **tp=2 helps where prefill dominates.** At 8 req/s, TTFT p50 is 143 ms (eager
  is 2.6 s), and at 16 req/s it is 7.6 s against 9.0 s for tp=1 graphs. The
  knee does not move, though: both tp=1 and tp=2 lose the ITL SLO between 4 and
  8 req/s, because decode steps wait behind other requests' prefill steps (the
  open "five steps per token" question above).

Takeaway for the write-up: for an 8B model that fits on one H200, tp=2 buys
lower prefill latency under load but no extra goodput at this SLO, and without
CUDA graphs it is strictly worse than tp=1. The 4×H200 `tp_bench` (tp 1/2/4,
token-sized prompts) is queued to measure the full curve.
