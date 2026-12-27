# scripts/

Slurm batch scripts and cluster helpers.

Hardware selection by purpose (docs/PRD.md §8/O1):
  gpu-l40s   8/node, 0.78x A100 SU rate  -> scheduling + routing results
  gpu-a100   2/node (one 8-GPU node)     -> continuity with engine numbers
  gpu-h100   8/node, 2.43x A100 SU rate  -> absolute-throughput claims only
  gpu-h200   8/node, 2.43x A100 SU rate  -> absolute-throughput claims only

QOS:
  preemptible        8h cap               -> development and correctness ONLY
  standard (billed)  up to 32 GPUs, 3d    -> first-stage published benchmarks

Calibrate SU burn with one instrumented job (the cluster's quota tool before/after) before
budgeting a multi-GPU campaign. The ~0.28 SU/A100-GPU-hr figure in the PRD is a
two-sample inference and should not be planned against.

Cross-engine study (docs/xengine/SPEC.md), run on H200 in jobs 13931401-13931403 and 13933751:
  xengine/setup_envs.sh   one env each for vLLM and SGLang at pinned versions
  xengine/xengine.sbatch  every arm on one GPU in one allocation, then render

Vision-language serving (docs/vlm/RUNBOOK.md), run on L40S, preemptible QOS only:
  vlm/setup_env.sh, vlm/fetch_assets.sh   environments, model and image download
  vlm/m0_*.sbatch ... vlm/m5_gate.sbatch  reference outputs and correctness gates
  vlm/e1.sbatch ... vlm/e6.sbatch         experiments E1 to E6 (resumable)
  vlm/summarize.py                        rebuilds results/vlm/SUMMARY.md
