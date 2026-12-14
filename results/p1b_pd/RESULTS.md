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
