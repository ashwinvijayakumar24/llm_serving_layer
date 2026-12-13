# W4 rerun after the prefix-cache fix (F-004)

**Job:** 17081164, PACE `gpu-h200`, 1× H200, code `0d1c5ef`. All five arms, three concurrencies, three repetitions each, the same harness and settings as the original W4 run (`results/xengine/W4`, job 13933751). All 45 points are valid.

W4 is the forced-preemption workload: an equal, deliberately small KV pool (2,048 blocks, 32,768 tokens), so every engine has to pause and evict sequences. The question for this rerun was narrow. Before the fix, turning our prefix cache ON made preemption much worse, because cached blocks were not given back to running sequences. Does the fix close that gap? The success criterion set in advance was: with the prefix cache on, preemptions within 2× of the cache-off arm.

## Result: the fix works, and the cache now reduces preemption

Median over 3 repetitions:

| Arm | Concurrency | Preemptions before | Preemptions after | Failed requests before → after |
|---|---|---|---|---|
| ours (cache on) | 4 | 141 | 0 | 15 → 0 |
| ours (cache on) | 16 | 1,832 | 725 | 3 → 0 |
| ours (cache on) | 32 | 3,901 | 1,271 | 2 → 0 |
| ours-noprefix | 16 | 937 | 937 | 0 → 0 |
| ours-noprefix | 32 | 3,605 | 3,705 | 0 → 0 |

- With the cache on, preemptions fell 2.5–3× at concurrency 16 and 32, and to zero at 4.
- The cache-on arm now preempts **less** than the cache-off arm: 0.77× at concurrency 16 and 0.34× at concurrency 32. The criterion (within 2×) is met with room to spare.
- Failed requests went from 12–18 per point to zero.
- The cache-off arm barely moved (937 → 937, 3,605 → 3,705), which is the control: the change is specific to the cache path.

Goodput at concurrency 16 (requests per second that met the SLO) rose from 0.24 to 0.67 with the cache on. Block-level prefix hit rate rose from about 0.2 to 0.3: blocks that used to be evicted to make room are now kept and reused.

## What did not improve

- **The TTFT tail (time to first token, 99th percentile) at concurrency 16 is still bad with the cache on:** 5.7 s, against 1.1 s with it off. The median is the same in both arms (about 0.5 s). A small group of requests still waits a long time. That points at admission order under pressure, not at the cache returning blocks. It is the next thing to look at for this workload.
- **The gap to vLLM and SGLang is unchanged.** At concurrency 16 they deliver about 5,500–5,800 output tokens/s; we deliver 780–900. This run used code from before CUDA-graph decode (results/p05_cuda_graph), and it uses recompute preemption, which re-runs prefill for every preempted sequence (1.18 M tokens recomputed at concurrency 16). The engines we compare against preempt 20–45 times in the same conditions; we preempt hundreds of times. Graphs will help the step time; the preemption count is a scheduling-policy gap.

## Artifacts

`W4/<arm>/concurrency<c>_rep<r>.json` (per-point metrics, counters, validity), server logs per arm, and `xengine_17081164.log`. This is a scratch output directory, so the harness did not re-render docs/xengine/BENCHMARKS.md; those tables still show the pre-fix run.
