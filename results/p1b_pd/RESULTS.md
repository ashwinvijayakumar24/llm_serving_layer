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
