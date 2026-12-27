# Runbook: vision-language serving on the cluster

How to rebuild everything the vision work needs on the cluster and rerun each
step. Cluster rules (preemptible queue only, named GPU types, no heavy work on
the login node) are the same as for the rest of the repository.

Paths below use `$STORE`, the project storage directory on the cluster.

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

## M1 to M5: correctness gates

Each gate is one GPU job, submitted from the repository root after
`mkdir -p logs`. A gate must pass again after any change under `serving/`.

| Gate | Command | Passes when |
|---|---|---|
| M1 text gate | `sbatch scripts/vlm/m1_gate.sbatch` | The language model alone matches Hugging Face on text prompts |
| G1, encoder | `sbatch scripts/vlm/m2_gate.sbatch` | Encoder output matches Hugging Face on the saved pixel tensors |
| G2, full model | `sbatch scripts/vlm/m3_gate.sbatch` | Greedy output matches the reference on the 20 gate pairs |
| G3, HTTP server | `G2_RULE=near_tie sbatch --export=ALL scripts/vlm/m4_gate.sbatch` | Nine server configurations give the same tokens |
| GPU tests | `sbatch scripts/vlm/m5_gate.sbatch` | `tests/test_mm_gpu.py` passes |

Results go to `results/vlm/m1/` to `m5/<GPU name>/`. Set `OUT=...` on the M4
and M5 jobs to keep an earlier run's files. Set `PORT=...` when two jobs may
land on one node: two servers on one port made a whole run invalid once
(FINDINGS V-029).

## M7: experiments

| Experiment | Command | Points |
|---|---|---|
| E1, cost of one image | `sbatch scripts/vlm/e1.sbatch` | 11 |
| E2, image share against load | `MANIFEST=$PWD/bench/vlm/manifest_coco_all.json sbatch --export=ALL scripts/vlm/e2.sbatch` | 23 |
| E3, tile cap | `sbatch scripts/vlm/e3.sbatch` | 12 |
| E4, image cache | `MANIFEST=$PWD/bench/vlm/manifest_coco_all.json sbatch --export=ALL scripts/vlm/e4.sbatch` | 22 |
| E5, prefix cache and lazy mode | `sbatch scripts/vlm/e5.sbatch` | 9 |
| E6, against vLLM | `sbatch scripts/vlm/e6.sbatch` | 7 per engine |

* **Resuming.** A job skips points that already have a complete file. E2 and
  E4 do not fit in one hour and submit their own continuation. To run only
  some points: `POINTS=a,b sbatch --export=ALL ...`.
* **Image lists.** `bench/vlm/manifest_coco.json` has 1,000 images. E2 and E4
  need more distinct images than that for their 150-second windows, so they
  take the 5,000-image list through `MANIFEST` (FINDINGS V-032). Build it
  with `make_manifest.py --all`.
* **Output.** `results/vlm/<experiment>/<GPU name>/<engine>/<point>.json`,
  plus `index.json` and server logs under `_logs/`.
* **Summary.** `python3 scripts/vlm/summarize.py` rebuilds
  `results/vlm/SUMMARY.md`, the tables the write-up quotes.

### Reading a point's validity

Every point file has `validity.valid` and `validity.reasons`.

| Reason text | Meaning |
|---|---|
| "Steady state NOT verified", low latency, all requests completed | Too few requests in flight for the trend test (1 to 2 requests per second). Usable, labelled |
| "Steady state NOT verified", latency in seconds | The offered rate is above what the server sustains |
| "SERVER ENGINE DIED during this point" | The server crashed. The runner restarts it; read the server log |
| HTTP 400 on every request of one engine | A server flag is missing (vLLM needs `--trust-request-mm-kwargs` for per-request image size, FINDINGS V-032) |

Also search the server logs for "Address already in use" and "out of memory".

## Server settings for images

| Environment variable | Default | Effect |
|---|---|---|
| `SERVING_IMAGE_CACHE_BYTES` | 2 GiB | Size of the cache of encoder output. 0 turns it off |
| `SERVING_IMAGE_CACHE_LAZY` | 0 | 1 skips the encoder when the prefix cache already holds the image |
| `SERVING_MAX_ENCODE_TILES_PER_STEP` | 0 (no cap) | Most tiles the encoder may process per scheduler step |
| `SERVING_ENCODE_AHEAD_BYTES` | 512 MiB | Most encoded-image memory that requests waiting for the language model may hold. Start-up reserves it |
| `SERVING_MAX_IMAGES_PER_REQUEST` | 4 | Requests with more images are refused |

## Before committing result files

Job logs and artifacts contain the cluster user name, home paths and account
name. Replace them under `results/vlm/` only (older result folders are left as
they are):

```bash
grep -rlE "$USER|/storage/" results/vlm | xargs sed -i \
  -e "s#/storage/home/[a-z0-9/]*/$USER#\$HOME#g" \
  -e "s#/storage/project/[a-z0-9-]*/$USER#\$HOME/ps-store#g" \
  -e "s#$USER#USER#g"
```

Then replace the Slurm account name with `ACCOUNT` the same way, and check
with `grep -r` that neither string is left.
