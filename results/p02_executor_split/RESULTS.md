# Phase 0.2 — scheduler/executor split: GPU gate rerun

**Code:** `0d1c5ef` (executor split on top of the F-004/F-006/F-007 fixes in `c48c545`).
**Job:** 17081166, PACE `gpu-h200`, QOS `embers`, 1× H200, 2026-12-12 23:23–23:27 CST.
**Log:** `all_gates_h200_17081166.log` (this directory).

## Outcome

| Gate | Result | Notes |
|---|---|---|
| P1 paged == contiguous | PASS | |
| P1 FlashInfer differential | PASS | |
| P2 batch invariance | PASS | |
| P3 preemption equality (recompute and swap) | PASS | The swap path now runs through `SchedulerOutput` ops replayed by `UniprocExecutor`. |
| P4 cache correctness at uniform chunk shape | PASS (4/4 structures) | This is the cache's own correctness gate. |
| P4 cache on == off at production chunk sizes | FAIL (system, conversational, adversarial) | **Pre-existing; not a regression.** See below. |
| P4 adversarial block-boundary sweep | PASS (16/16 offsets) | |

## Why the P4 production-chunk failure is not caused by this change

The same three structures failed in the original P4 run (`results/p4/p4_gate_11611626.log`, lines 41–43), before any of this work.

`docs/RISK_REGISTER.md` (R4) and `results/p4/RESULTS.md` §"Not claimed" both record why. A cache hit changes how many prompt tokens a request prefills, so the prefill is split into differently sized chunks. The engine's `linear` is not bit-stable across chunk shapes, so fp16 rounding differs, and on random-token prompts that is enough to flip a near-tie. With uniform one-block chunks, the shapes match and the output is bit-identical (the uniform-chunk gate above passes).

The swap/preemption code changed in this phase. P3 exercises it and passes bit-identically.
