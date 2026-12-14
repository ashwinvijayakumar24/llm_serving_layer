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
queued transfer holds its KV in host RAM (~0.8 GB for a 6k-token prompt), and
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
  6k-token prompt at **5.7 GB/s, 46 ms per pull**. That rate means the copy is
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
both GPUs. Colocated wins at every rate. This is the expected result for this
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
