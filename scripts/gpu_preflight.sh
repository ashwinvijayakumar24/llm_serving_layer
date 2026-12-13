#!/bin/bash
# Source from an sbatch: fail fast when an allocated GPU already holds memory.
# Job 17081958 lost every arm to OOM because GPU 0 of its allocation still held
# 43.6 GiB from a process that was not part of the job.
gpu_preflight() {
    local limit_mib=${1:-2048} bad=0
    while IFS=, read -r idx used; do
        used=${used// /}
        if [ "${used:-0}" -gt "$limit_mib" ]; then
            echo "PREFLIGHT FAIL: GPU $idx already has ${used} MiB in use before the job started"
            bad=1
        fi
    done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
    return $bad
}
