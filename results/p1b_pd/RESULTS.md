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
