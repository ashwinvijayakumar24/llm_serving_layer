# Phase 1B — disaggregated prefill/decode

## L40S×2, job 17081958: no data (environment failure)

Every arm (colocated, pd_ipc, pd_host) failed at server start with CUDA OOM.
GPU 0 of the job's own allocation already held 43.6 GiB in a process that was
not part of the job (`logs/pd_bench_17081958.out`, line 66). The job could see
only its 2 allocated GPUs, so this was not a device-numbering mistake. The most
likely cause is a stale process from an earlier job on that node.

Fix: every GPU sbatch now sources `scripts/gpu_preflight.sh` and aborts with
exit 3 if an allocated GPU already holds more than 2 GiB, instead of
spending its allocation on OOMs. The benchmark is resubmitted.

## Job 17099905 (2×L40S): no data, and a correction to 17081958

The first replica (`r0`) printed its config line and then went silent for
the full 600 s health deadline: no error and no further output. The script
then moved to the next arm with `|| continue`, which skipped `stop_all`,
so `r0` kept 43.6 GiB on GPU 0. Every later arm ran out of memory next to
it.

**Correction.** The "foreign process" blamed for job 17081958's out-of-memory
error had the same size (43.6 GiB) and the same signature. It was most
likely this same leaked replica, not another user's job. The GPU preflight
check passed in both jobs, which is consistent with that: the memory was
taken after the job started.

**Root cause found (job 17120439).** The replica was not hung. The script
built its ports as `95${B}1`, where `B` is the job ID's last two digits, so
the port was 95391 here and 95581 in job 17081958. Ports stop at 65535, so
no replica could ever bind, and the health check could never pass. Both P/D
failures came from this single bug. Ports are now `7${B}1`–`7${B}3`, which
stays in range. The fixes below stay in place as well:
- a failed start now stops every server already started, with `kill -9`
  and a GPU memory printout;
- the health deadline is `HEALTH_TIMEOUT_S` (default 900 s);
- a missed deadline sends `SIGUSR1`, and the server answers with every
  thread's stack, so the log will show where startup hangs.


## Job 17123536 (2×L40S): ports fixed, three new problems found

The replicas started this time (26 s), and all three arms ran. None of
them produced usable numbers. The colocated arm's router dispatched 974
requests, retried 308 and shed 753. Both P/D arms ended mostly in errors,
and Slurm killed the job for host memory (100 GB peak RSS, 96 GB limit).

1. **The prompts were ~3× larger than labeled.** `--prompt-tokens 2048`
   produced ~6,200-token prompts, and some were up to 24,600 tokens, so
   about 1 in 5 requests were over the 8,192-token cap (HTTP 413). See
   `results/PROMPT_LENGTH_CORRECTION.md`, which covers every benchmark built
   on the same generator.
2. **The router quarantined a replica on each 413.** It treated every
   non-429 status as a replica fault, so it quarantined each replica about
   143 times and then shed requests while both were out. Fixed: 4xx client
   errors are returned to the client without quarantine or retry (new test).
3. **The P/D prefill replica ran out of GPU memory** on full-prompt logits
   (422–512 MiB allocations, 105 MiB free). Fixed: `SERVING_EXTRA_HEADROOM_GB`
   (6 GB for the prefill replica in `pd_bench`), plus `--mem=180G` for the
   host-staging arm.

`pd_bench` now uses `--prompt-unit token`, so the 2,048-token label is real.
Raw files are in `NVIDIA_L40S/run_17123536/`.

## Job 17129719 (2×L40S, commit 844c89b): first full run; P/D starves on its decode side

All three arms ran end to end with the port fix, the router 4xx fix, real
token-sized prompts (`--prompt-unit token`, mean 2048 tokens) and 6 GB of extra
prefill headroom. Raw data: `NVIDIA_L40S/run_17129719/` (the proxy log is
trimmed to its last 3000 non-traceback lines; it was 86k lines).

Goodput (req/s inside the SLO: TTFT ≤ 1 s, ITL ≤ 50 ms) and TTFT in ms.
`valid` is the harness's own check (dispatch drift, enough samples); several
low-rate cells are flagged only for too few samples.

| rate | colocated goodput / attain / TTFT p50 | pd_ipc | pd_host |
|---|---|---|---|
| 0.5 | 0.58 / 100% / 291 | 0.58 / 100% / 440 | 0.18 / 31% / 506 |
| 1 | 1.07 / 100% / 233 | 0.93 / 88% / 67 | 0.02 / 2% / 90 |
| 2 | **1.77 / 91% / 268** | 0.10 / 5% / 343 | 0.00 / 0% / 1592 |
| 3 | 1.77 / 59% / 297 | 0.02 / 1% / 532 | 0.00 |
| 4 | 0.52 / 12% / 621 | 0.00 / 0% / 10429 | 0.00 |
| 6 | 0.02 / 0% / 1273 | 0.00 / 0% / 36755 | 0.00 |

**Colocated (two ordinary replicas behind the router) is now a clean
baseline:** the knee is between 2 and 3 req/s at 2048-token prompts on L40S.

**P/D's numbers are not a measurement of P/D; they are a bug.** The health
snapshots show the chain:

* Prefill replica: 1495 KV leases granted, only 268 released by a decode pull,
  1141 expired. The 86 leases still held pinned 10859 of 11015 blocks, so the
  prefill pool was full of KV that nobody would ever read.
* Decode replica: 14059 of 14087 blocks sat in the prefix cache with **0
  reclaimed**, nothing running, and 1.8 M idle steps. Its connector made only
  269 pulls.

Cause: `Scheduler._admit_prefilled` asked `allocator.can_allocate(need)` and
stopped there. Local admission (`_can_admit`) falls back to evicting idle cached
blocks; transfer admission did not. As soon as the decode replica's pool filled
with cached blocks of finished requests, it never admitted another transfer.
That is why pd_ipc looked fine at 0.5–1 req/s (the pool had not filled yet) and
fell off a cliff right after.

The host-memory OOM kill (MaxRSS 180 GB) is the same bug seen from pd_host: each
queued transfer holds its KV in host RAM (~0.27 GB for a 2k-token prompt, more
while it is also held as HTTP bytes and a torch.load buffer), and
the stuck queue grew until the kernel killed the decode server. Its health file
is empty for that reason.

Fixes:

* `_admit_prefilled` now calls `_reclaim_cache(need)` before giving up.
  Test `test_injection_reclaims_idle_cached_blocks` fails without the fix.
* New `SchedulerConfig.max_injecting_host_bytes` (16 GiB): host-staged payloads
  beyond it are shed with 429 instead of queued. Test
  `test_host_payload_queue_is_bounded_in_bytes`.

## Job 17138567 (2×L40S, commit 1ab0d49): pd_ipc now works; pd_host still OOMs

Same workload and fixed SLO as 17129719 (2048-token prompts via
`--prompt-unit token`, 128 output tokens, TTFT < 2 s, p95 ITL < 150 ms, the
same for every arm). Data: `NVIDIA_L40S/run_17138567/`.

| rate | colocated attain / goodput | pd_ipc attain / goodput | pd_ipc misses | pd_host |
|---|---|---|---|---|
| 0.5 | 100% / 0.58 | 100% / 0.58 | none | 14% |
| 1 | 100% / 1.07 | 89% / 0.95 | 7 ITL | 3% |
| 2 | **91% / 1.78** | 35% / 0.68 | 76 ITL | 0% |
| 3 | 55% / 1.65 | 0% | 163 ITL, 16 TTFT | 0% |
| 4 | 12% / 0.52 | 0% | 202 ITL, 46 TTFT | 0% |
| 6 | 1% / 0.08 | 0% | 369 TTFT | 0% |

### pd_ipc: the decode-side fix worked; the transfer is on the critical path

* Every request completed at every rate (369/369 at 6 req/s). Prefill leases:
  1589 granted, 1589 released, **0 expired** (17129719: 1141 expired). The decode
  replica reclaimed 168,149 cached blocks to admit transfers.
* It still loses to colocated, and the misses are on **ITL**, not TTFT. The
  decode replica's connector pulled 412 GB in 1589 pulls over 72.5 s: 259 MB per
  prompt (mean ~2,000 tokens at 131 KB of KV per token; these runs use
  `--prompt-unit token`, so the sizes are real) at **5.7 GB/s, 46 ms per pull**. That rate means the copy is
  not a direct GPU-to-GPU transfer over PCIe; it is staged.
* The pull runs inside the decode step, so every sequence decoding on that
  replica waits for it. Steps with an injection took 72–93 ms against ~29 ms for
  plain decode. At 2 req/s, each request sees roughly a dozen of these stalls
  over its 128 tokens; at 3 req/s two or more land in the same step, and p95
  ITL crosses 150 ms.
* Three of the four steps over 250 ms were **GC pauses** (205–236 ms inside one
  step), the same pathology as Phase 3.

So at a 1:1 split on two PCIe GPUs, P/D halves the decode capacity (one GPU
decodes everything) and adds a blocking transfer, while colocated decodes on
both GPUs. Colocated wins at every rate from 1 req/s up (at 0.5 both meet the
SLO for every request). This is the expected result for this
hardware; P/D pays off when prefill interference is the bottleneck and the
transfer is cheap (NVLink, or overlapped with decode).

### pd_host: OOM-killed again (MaxRSS 188 GB)

The prefill side shows the 17129719 pattern (1170 of 1527 leases expired), and
the decode server's log ends with no traceback: the kernel killed it. The new
16 GiB queue budget never got a chance to act. `/v1/pd/decode` downloaded the
~260 MB payload, then `torch.load` made more copies, and only then did
`add_prefilled` check the budget. Hundreds of concurrent requests each held
several hundred MB before any could be refused.

Fixes (commit after 1ab0d49):

* The decode endpoint estimates the payload size from the descriptor and sheds
  with 429 **before** downloading. Bytes being downloaded are counted against the
  same budget.
* At most `SERVING_PD_HOST_FETCHES` (default 4) host downloads run at once.
* Test `test_pd_decode_sheds_host_payload_before_downloading` fails without the
  fix.
* `gc.freeze()` after model load (`SERVING_GC_FREEZE=1` by default), aimed at
  the 200+ ms collection pauses.

Follow-up, not built: run the KV pull on a side CUDA stream and admit the
sequence a step later, so a transfer overlaps decode instead of stalling it.

## Job 17144372 (commit 2eb5ae5: shed before download, gc.freeze)

Same setup as 17138567: 8B on 2×L40S, 2,048-token prompts, 128 output tokens,
SLO 2,000 ms TTFT / 150 ms p95 ITL for every arm. Data in
`NVIDIA_L40S/run_17144372/`, logs in `logs/*17144372*`.

### What changed

* **pd_host no longer runs out of memory.** The run finished all three arms.
  Shedding before the download works.
* **Colocated and pd_ipc reproduce 17138567** within noise. Colocated: 100%,
  100%, 91%, 70%, 14%, 0% at 0.5–6 req/s (17138567: 100, 100, 91, 55, 12, 1).
  pd_ipc: 100%, 88%, 34%, 0% at 0.5–3 req/s, 0 expired leases, the same
  412 GB over 1,589 pulls at about 47 ms each.
* **gc.freeze:** decode-side slow steps (over 250 ms) fell from 4 to 1 in
  pd_ipc. That is a small sample and only suggestive.

### pd_host: the headline numbers are wrong, and why

The summary reports pd_host attainment of 47–65% at 1–3 req/s, which would
beat pd_ipc. **It does not.** Two bugs made the result look better than it was:

1. **Failures were scored as completions.** The proxy's own counter shows
   1,034 of 1,589 requests failed at decode. When the decode replica shed a
   request (429), the proxy streamed the prefill's first token, then
   `finish_reason: "error"` and `[DONE]`. The load generator saw a token and a
   finish, and recorded "completed". Counting requests that got only one or two
   tokens, at least half of all pd_host requests failed at every rate from
   1 req/s up (30 of 64 at 1 req/s, 310 of 369 at 6 req/s). A one-token
   request has no inter-token gap, so it passed the SLO.
2. **The decode replica was starved by its own event loop.** The engine loop
   runs as a task on the same asyncio loop as the HTTP handlers. Packing the
   ~250 MB payload (GPU gather + `torch.save` on prefill) and unpacking it
   (`torch.load` on decode) ran synchronously on that loop, so each transfer
   froze every running sequence. Requests that did finish averaged 660 ms per
   token at 0.5 req/s (pd_ipc: 64 ms) and 1.3–2.7 s at higher rates. The
   stalls kept the decode budget full, which caused the 429s in item 1.

The first 429 was also final: the proxy gave up even though the prefill lease
still held the KV for another 30 s. 706 leases expired on the prefill side.

### Fixes (commit d25e32d)

* Host KV pack and unpack run in a worker thread (`asyncio.to_thread`).
* The proxy retries decode 429s with backoff (50 ms doubling to 1 s), up to
  80% of the lease. Counted as `decode_retries` in the proxy's `/health`.
* A decode failure after the first token now ends the stream with an error
  frame and no finish or `[DONE]`, the same convention as the router. The load
  generator also treats `finish_reason: "error"` as an error.
* Tests fail without each fix: `test_proxy_retries_decode_429_instead_of_failing`,
  `test_proxy_decode_failure_mid_stream_is_not_a_completion`,
  `test_in_band_error_finish_is_an_error_not_a_completion`.

Earlier results are not affected: colocated runs go through the router, which
already used the error-frame convention, and pd_ipc's proxy reported 0 errors
in both 17138567 and 17144372. Rerun: job 17157096.

## Job 17157096 (commit d25e32d: off-loop pack/unpack, 429 retries, honest accounting)

Same setup as 17144372. Data in `NVIDIA_L40S/run_17157096/`.

### The accounting is now honest

pd_host attainment is **0% from 1 req/s up**, not the 47–65% that 17144372
reported. Failed requests now show as failures: at 2 req/s, 68 of 117 are
`incomplete` (the proxy's error frame, no finish), and at 6 req/s 310 of 369
fail. Colocated and pd_ipc reproduce the two earlier runs within a few points
(colocated 100/100/91/68/12 %, pd_ipc 100/86/35/0 % at 0.5–3 req/s), and their
proxy and router report 0 errors, as before.

### pd_host is still slow, and not for the reason fixed

* **Requests still take ~625 ms per token at 0.5 req/s**, where there is no
  load to speak of.
* **The decode replica is not the bottleneck.** Its steps average 26 ms, it
  logged no errors, and the KV copy into the GPU takes 25 ms per transfer
  (11.5 s over 468 transfers).
* **The handoff is.** The proxy's counters give 22,624 s of handoff time
  (decode request to first decode token) for 589 successful decodes: **38 s
  per handoff**, against 0.41 s for pd_ipc. Spread over 127 tokens, 38 s is
  300 ms per token, so the handoff explains most of the per-token time.
* **The 429 retry loop is working but cannot keep up.** The proxy retried 9,208
  times and still failed 1,000 requests; 834 leases expired on prefill.
* **Python HTTP is a slow pipe for this.** Measured on the laptop, one 255 MB
  KV payload through uvicorn and httpx moves at 0.35–0.5 GB/s (545–757 ms) and
  stalls the receiving event loop for up to 160 ms. CUDA IPC moves the same
  bytes at 5.7 GB/s. At ~0.5 s per transfer the decode replica can take about
  2 host transfers per second at most, which is roughly where pd_host fails.

The 38 s handoff is still larger than download time alone explains, so a
diagnostic rerun (pd_host only, 0.5–2 req/s, job 17164653, commit 46d4063)
times each stage: waiting for a fetch slot, download, unpack, waiting for
injection on decode, and pack time on prefill.

**What this means for the P/D result.** pd_ipc is the P/D arm that answers the
plan's question on this hardware, and its conclusion stands: at a 1:1 split on
two PCIe L40S GPUs, colocated wins at every rate from 1 req/s up. pd_host exists for prefill and
decode on different machines; on one node, sending KV through Python HTTP is
the wrong transport, and a shared-memory or raw-socket path would be the fix.

## Where a pd_host handoff spends its time (job 17164653, commit 46d4063)

**Result: the handoff is a queue in front of a very slow download.** Each 259 MB
download takes 8.6 s, only 4 run at once, so the transport can carry about
0.47 transfers per second. That is below even the lowest offered rate
(0.5 req/s), so requests wait an average of 36 s just to start downloading.

Setup: pd_host only, 2×L40S, rates 0.5, 1 and 2 req/s, 60 s each, same
workload and SLO as job 17157096. One prefill and one decode server stayed up
across all three rates, so the stage totals below are cumulative over the run.

| Stage | Where | Count | Mean |
|---|---|---|---|
| Gather + `torch.save` | prefill | 232 | 228 ms |
| Wait for one of 4 fetch slots | decode | 344 | **36.3 s** |
| HTTP download | decode | 229 | **8.55 s** |
| `torch.load` | decode | 228 | 110 ms |
| Wait for injection into a step | decode | 220 | 60 ms |

The sum, about 45 s, matches the 38 s mean handoff measured in job 17157096.
The decode server also shed 353 requests (429) on its byte budget. Attainment
was 2.9%, 0% and 0% at 0.5, 1 and 2 req/s (completed 0.58, 0.58 and
0.83 req/s).

**The download is 15× slower than the same transfer in isolation.** On the
laptop, a 255 MB body through uvicorn and httpx took 0.55–0.76 s. Here it takes
8.6 s (about 30 MB/s on one machine, with no network involved). Packing,
unpacking and injection are small. The likely cause: both servers run the
engine loop on the same asyncio event loop as their HTTP handlers. The engine
loop's steps block that loop (decode steps ~26 ms, 2k-token prefill steps much
longer), and HTTP bytes only move between steps, so each body crawls through
in pieces. This is a hypothesis; the next run tests it by moving the download
onto its own thread with a blocking HTTP client, so it no longer waits on the
decode server's event loop.

Raw data: `NVIDIA_L40S/run_17164653/` (`health_*` hold `pd.host_timing`);
logs in `logs/*17164653*`.

## Downloading on a worker thread (job 17171421, commit e79b73d)

**Result: the hypothesis held. Moving the decode replica's download off its
event loop made each download 9× faster and removed the queue.** pd_host now
meets the SLO for 80% of requests at 0.5 req/s, against 2.9% before. It is
still below pd_ipc and well below colocated serving.

The change: the decode replica downloads and unpacks the KV on a worker thread
with a blocking HTTP client, so the bytes no longer wait for the engine's steps
(`SERVING_PD_HOST_DOWNLOAD=loop` restores the old path). The prefill side is
unchanged. Same workload, SLO and rates as job 17164653, on a different L40S
node.

| Stage (mean) | Before (17164653) | After (17171421) |
|---|---|---|
| Wait for a fetch slot | 36.3 s | 0.20 s |
| HTTP download, 259 MB | 8.55 s | 0.95 s |
| `torch.load` | 110 ms | 193 ms |
| Wait for injection | 60 ms | 96 ms |
| Pack on prefill | 228 ms | 370 ms |
| Requests shed (429) | 353 | 0 |

| Offered load | Attainment before | Attainment after | TPOT p50 after | pd_ipc (17157096) | Colocated (17157096) |
|---|---|---|---|---|---|
| 0.5 req/s | 2.9% | **80%** | 96 ms | 100% | 100% |
| 1 req/s | 0% | **45%** | 161 ms | 86% | 100% |
| 2 req/s | 0% | **12%** | 263 ms | 35% | 91% |

0.95 s per download is about 0.27 GB/s, close to what the laptop measured in
isolation (0.35–0.5 GB/s), so the decode side is no longer the problem. What
remains is the cost of the transport itself: about 1.6 s from pack to
injection per request, which caps one decode replica at roughly 4 host
transfers per second across 4 fetch slots, and the copy into the paged pool
inside the decode step. The prefill side still serves bytes from its event
loop and could be moved off it the same way. A shared-memory or raw-socket
transport would remove the HTTP and serialization cost altogether.

**The P/D conclusion does not change.** Colocated serving wins at every rate from 1 req/s up
on 2×L40S at a 1:1 split; pd_ipc is the better P/D transport on one machine.

Caveat: one run per rate; both runs' harness summaries list "working tree is
dirty" alongside the embers blocker, from files the harness itself writes.

Raw data: `NVIDIA_L40S/run_17171421/`; logs in `logs/*17171421*`.
