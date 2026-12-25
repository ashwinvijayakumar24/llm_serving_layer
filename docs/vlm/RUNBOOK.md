# Runbook: vision-language serving on PACE

How to rebuild everything the vision work needs on the cluster and rerun each
step. Cluster rules (free `embers` queue only, named GPU types, no heavy work on
the login node) are the same as for the rest of the repository.

Paths below use `STORE=$HOME/ps-simpliearn-0`.

## M0: environment, assets, reference

| Step | Where | Command | Ends with |
|---|---|---|---|
| 1. Get the code | login node | `cd $STORE && git clone https://github.com/ashwinvijayakumar24/llm_serving_layer.git` | |
| 2. Build environments | login node | `module load anaconda3 && bash scripts/vlm/setup_env.sh` | `SETUP_DONE` |
| 3. Download model and images | login node | `setsid nohup bash scripts/vlm/fetch_assets.sh > logs/vlm_fetch.log 2>&1 < /dev/null &` | `FETCH_DONE` |
| 4. Build the image list | login node | `$STORE/envs/vlm/bin/python scripts/vlm/make_manifest.py --images $STORE/datasets/coco/val2017` | 20 gate pairs |
| 5. Reference | GPU job | `sbatch scripts/vlm/m0_reference.sbatch` | `JOB_DONE` |
| 6. vLLM smoke test | GPU job | `sbatch scripts/vlm/m0_vllm_smoke.sbatch` | `JOB_DONE` |

Step 2 writes the installed versions to `results/vlm/_env/`. Step 4 writes
`bench/vlm/manifest_coco.json` and `bench/vlm/gate_pairs.json`, which are
committed; the images are not. Steps 5 and 6 write to
`results/vlm/m0/<GPU name>/`.

Step 5 also saves the exact input tensors of each gate pair to
`$STORE/vlm_scratch/ref_inputs/`. They are about 23 MB each and are not
committed. The encoder and model gates (M2, M3) read them, so both sides of
every comparison see identical pixels.

## What each M0 artifact is for

| File | Used by |
|---|---|
| `processor_check.json` | Proves `serving/multimodal/tiles.py` matches the real processor |
| `reference_fp16.json` | The gate: our fp16 output must equal this |
| `reference_fp32.json` | Logit margins, to tell a near-tie from a bug |
| `reference_bf16.json` | Context: how far number format alone moves output |
| `reference_summary.json` | fp16 and bf16 against fp32, per pair |
| `vllm_smoke/vllm_smoke.json` | Whether the comparison arm is possible at all |
