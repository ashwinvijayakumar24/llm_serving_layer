# Findings log: vision-language serving

Append-only. Every surprise, error, mishap and measured number from the vision
work goes here as it happens, newest at the bottom. An entry is never edited to
look better later; a correction is a new entry that names the one it corrects.

The model is `HuggingFaceTB/SmolVLM2-2.2B-Instruct` at revision `be92141c`.
Terms used below: a *tile* is one 384-pixel square the image is cut into; an
*image token* is one prompt position whose embedding is replaced by a vector
from the vision encoder.

## Entry format

- **When / where:** date, and the job id or machine
- **What:** what was observed
- **Why it matters:** the consequence for the design or the measurements
- **Action:** what was done about it

---

## V-001 — the checkpoint is stored in 32-bit floats, not bf16

- **When / where:** 2026-12-25, read from the safetensors file headers on the Hub.
- **What:** all 657 tensors are `F32`, and the top-level `config.json` says
  `"torch_dtype": "float32"`. Only the nested `text_config` and the model card's
  example say bf16. The first planning pass assumed a bf16 checkpoint.
- **Why it matters:** the correctness gate compares our fp16 stack with a
  reference. With an fp32 checkpoint the reference can be loaded in fp16 from
  the same weights, so number format is the same on both sides and the only
  difference left is our code.
- **Action:** `scripts/vlm/hf_reference.py` writes the reference in fp32, fp16
  and bf16. fp16 is the gate; fp32 supplies logit margins; bf16 is context.

## V-002 — token cost depends on aspect ratio, not on input resolution

- **When / where:** 2026-12-25, read from `preprocessor_config.json` and the
  `transformers` image processor source.
- **What:** the processor resizes every image so its longest edge is 1536
  pixels (upscaling small ones), then cuts 384-pixel tiles and adds one
  downscaled copy of the whole image. The long side is always 4 tiles. Cost is
  `81 x (4k + 1)` image tokens, where `k` is the short side's tile count:

  | Shape | Tiles | Image tokens |
  |---|---|---|
  | near square | 17 | 1,377 |
  | 4:3 or 3:2 | 13 | 1,053 |
  | 2:1 | 9 | 729 |
  | 4:1 | 5 | 405 |

  A 640 x 480 photo and a 1024 x 768 photo cost the same.
- **Why it matters:** an experiment that varies input resolution would measure
  nothing. COCO val2017 has no photo wider than 640 pixels and nearly all of it
  lands on 1,053 tokens.
- **Action:** the cost experiment sweeps the processor's `longest_edge` setting
  (81, 405, 810, 1,053 tokens for a 4:3 photo). The arithmetic is
  `serving/multimodal/tiles.py`, tested in `tests/test_mm_tiles.py`.

## V-003 — the output head is not tied to the input embedding table

- **When / where:** 2026-12-25, safetensors headers plus one sampled slice of
  each tensor.
- **What:** `lm_head.weight` and `model.text_model.embed_tokens.weight` are both
  stored and their values differ. Top-level `tie_word_embeddings` is `false`.
- **Why it matters:** `serving/model/loader.py` aliases the embedding table as
  the output head when `lm_head.weight` is absent and the config says tied. That
  path must never run for this model: it would produce fluent, wrong logits.
- **Action:** M1 loads `lm_head.weight` explicitly and tests that the two
  tensors are different objects.

## V-004 — `transformers` 5.x cannot build the SmolVLM image processor without torchvision

- **When / where:** 2026-12-25, development Mac, `transformers` 5.10.1, no
  torchvision installed.
- **What:** `AutoProcessor.from_pretrained` failed with "Unrecognized image
  processor ... Should have a `image_processor_type` key", although the key is
  present and correct. The real cause is the missing torchvision: both
  `SmolVLMImageProcessor` and `SmolVLMImageProcessorPil` raise "requires the
  Torchvision library" when constructed directly.
- **Why it matters:** the error message points at the config file, which is
  fine. A fresh environment without torchvision would fail the same way on the
  cluster and waste a job.
- **Action:** `scripts/vlm/setup_env.sh` and the `vlm` extra in `pyproject.toml`
  install torchvision. The processor check moved from the Mac to the cluster.

## V-005 — Cluster unreachable at the start of M0

- **When / where:** 2026-12-25, development Mac.
- **What:** `ssh <cluster>` timed out. The VPN was not connected.
- **Why it matters:** every M0 step that needs the cluster (environment,
  downloads, reference job, vLLM smoke test) waits on it.
- **Action:** all M0 scripts were written and committed first, so the cluster
  steps can run as soon as the VPN is up.

## V-006 — environments built; installed versions

- **When / where:** 2026-12-25, cluster login node. Records in `results/vlm/_env/`.
- **What:** two environments were built from an empty project folder.

  | Environment | torch | torchvision | transformers | Other |
  |---|---|---|---|---|
  | `vlm` (ours and the reference) | 2.13.0+cu130 | 0.28.0 | 5.17.0 | tokenizers 0.23.3, Pillow 13.0.0 |
  | `vlm-vllm` | 2.13.0+cu130 | 0.28.0 | 5.17.0 | vLLM 0.31.0, flashinfer 0.7.0.post1 |

  The model download is 8.4 GB and COCO val2017 is 5,000 images (777 MB zip).
- **Why it matters:** both environments resolved the same `transformers`, so the
  reference and the vLLM arm run the same image-processor code.
- **Action:** none. FlashInfer and the engine submodule join `vlm` in M1.

## V-007 — the image list: what COCO looks like in tiles

- **When / where:** 2026-12-25, `bench/vlm/manifest_coco.json` (1,000 photos,
  seed 20261225).
- **What:** tile layouts (rows x columns) in the sample:

  | Layout | Photos | Image tokens |
  |---|---|---|
  | 3x4 (landscape) | 668 | 1,053 |
  | 4x3 (portrait) | 217 | 1,053 |
  | 4x4 (near square) | 102 | 1,377 |
  | 2x4 | 11 | 729 |
  | 4x2 | 1 | 729 |
  | 1x4 | 1 | 405 |

  88.5% of the photos cost exactly 1,053 image tokens.
- **Why it matters:** confirms V-002 on real data. Load experiments get a nearly
  uniform cost per image, which is what they want.
- **Action:** the 20 gate pairs take 8 of 3x4, 5 of 4x3, 5 of 4x4, and one each
  of 2x4 and 4x2, so every layout the defaults produce often is exercised.

## V-008 — the processor check would not finish on the login node

- **When / where:** 2026-12-25, cluster login node.
- **What:** `hf_reference.py --processor-only` (60 calls to the image processor,
  no model) ran for over ten minutes on the login node without finishing, and
  the process was gone when checked. No result file was written. The cause was
  not established; the login node has 192 cores visible but limits each user,
  which makes PyTorch start far more threads than it may use.
- **Why it matters:** the login node is the wrong place for anything that runs
  PyTorch, even without a GPU.
- **Action:** the check runs inside the GPU job, where it was already the first
  step of `m0_reference.sbatch`.

## V-009 — two mistakes of mine while waiting on the login node

- **When / where:** 2026-12-25, development Mac driving the cluster over SSH.
- **What:** (1) A wait loop used `pgrep -f hf_reference.py` inside an SSH
  command whose own command line contained that text, so it matched itself and
  always reported "running". (2) `pkill -f` with the same pattern killed the
  SSH session's own shell. After several quick reconnects the login node also
  stopped answering for a while.
- **Why it matters:** a wait loop that can never see "finished" wastes time and
  hides a dead process.
- **Action:** process checks use a pattern that cannot match itself
  (`[h]f_reference`), waits watch for a result file or a Slurm job state, and
  SSH calls are spaced out and carry keep-alive timeouts.

## V-010 — correction to V-008: the processor check did finish, and it passed

- **When / where:** 2026-12-25, cluster login node.
- **What:** V-008 says the check never finished. That was wrong. The result
  file appeared at 16:46, about 25 minutes after the start, after I had stopped
  looking. All 60 probe cases match `serving/multimodal/tiles.py` (0
  mismatches), and the 640 x 480 example prompt is 1,097 tokens, as predicted.
- **Why it matters:** the tile arithmetic is confirmed against the real
  processor (transformers 5.17.0). The slowness finding in V-008 still holds.
- **Action:** the result is at `results/vlm/m0/login/processor_check.json` on
  the cluster and will be committed with the other M0 results.

## V-011 — a half-precision Hugging Face model does not use position ids 0 to 728

- **When / where:** 2026-12-25, development Mac, transformers 5.10.1, found
  while writing the vision encoder.
- **What:** `SmolVLMVisionEmbeddings.forward` casts patch coordinates to the
  model's number format before bucketing them, while the bucket boundaries stay
  in fp32. In fp32 the position ids are 0 to 728. In fp16, 560 of the 729
  positions get a repeated or shifted id (a row starts 0, 1, 2, 2, 4, 4, 5, 7).
  In bf16, 288 positions are wrong. Not yet checked on transformers 5.17.0.
- **Why it matters:** gate G2 compares our output with Hugging Face fp16
  token by token. If our encoder uses the correct ids (0 to 728) and the
  reference does not, a mismatch could be the reference's rounding, not our bug.
- **Action:** `encode_images` defaults to 0 to 728 and accepts explicit ids;
  `hf_position_ids(dtype)` reproduces the Hugging Face arithmetic. The G1 gate
  measures fp16 both ways (`same_ids` and `arange`) and records the ids Hugging
  Face used at run time. The choice of reference for G2 is made after G1 runs.

## V-012 — lazy mode rarely applies to a new question about a known image

- **When / where:** 2026-12-25, development Mac, found while wiring the image
  cache into the scheduler. A design finding, not a measurement.
- **What:** lazy mode skips the encoder when the prefix cache already holds the
  key-value state covering the image. The prefix cache shares whole 16-token
  blocks, so the cached state covers an image only if a block boundary falls
  after the image's last position inside the part of the prompt two requests
  share. In SmolVLM2's layout one marker token follows the image before the
  question starts, so two different questions about the same image usually do
  not qualify. Identical prompts and multi-turn history do.
- **Why it matters:** the plan expected lazy mode to help the "same image, new
  question" workload. For that workload the saving will come from the image
  cache (encode skipped) and from the prefix cache up to the last full block,
  not from lazy mode.
- **Action:** kept as designed; the experiments will show the size of the
  effect. Predictions are not edited after the fact.

## V-013 — all code for M1 to M6 written before any GPU check has run

- **When / where:** 2026-12-25, development Mac.
- **What:** while the M0 jobs waited in the queue, the code for M1 to M6 was
  written and tested on CPU with fake models: 1,458 tests pass, 89 are skipped
  (they need a GPU, the weights or the real tokenizer). No gate (M1 text gate,
  G1, G2, G3) and no GPU test has run. Not measured: text-only throughput
  within 2%, encoder memory per tile (32 MiB is an estimate from shapes),
  whether an fp16 encode is bit-identical across batch compositions.
- **Why it matters:** the milestone tags `vlm-m1` to `vlm-m6` mean "gate
  passed", so none of them exists yet. Expect fixes when the gates first run.
- **Known flaky test (not from this work):**
  `tests/test_loadgen.py::test_dispatch_continues_while_the_server_is_stalled`
  failed once and passed on rerun; it is timing-based.

## V-014 — M0 reference outputs: half precision agrees with full precision on only 9 of 20 pairs

- **When / where:** 2026-12-26, job 17658299, NVIDIA L40S, preemptible queue,
  commit `7613783`, transformers 5.17.0. The job waited 9.5 hours and ran for
  2 minutes 53 seconds.
- **Files:** `results/vlm/m0/NVIDIA_L40S/` (`processor_check.json`,
  `reference_fp32.json`, `reference_fp16.json`, `reference_bf16.json`,
  `reference_summary.json`, `job_17658299.out.txt`).
- **What:**
  - Processor check: 60 of 60 probe cases match `tiles.py`; the 640 x 480
    example prompt is 1,097 tokens. Token-count mismatches in the 20 gate
    pairs: 0 in every precision.
  - Greedy output, 64 new tokens, against fp32: fp16 is identical on 9 of 20
    pairs and the first token matches on 18 of 20. bf16 is identical on 10 of
    20 and the first token matches on 19 of 20.
  - The fp32 top-2 logit margin at the first fp16 divergence ranges from 0.007
    to 0.232; only 2 of the 11 divergences are below 0.05. Two pairs (p03,
    p08) diverge at the very first token.
  - Peak GPU memory: 10.41 GB in fp32, 5.22 GB in fp16 and bf16. Model load:
    58 s in fp32 (cold file cache), 1.6 s afterwards. Total generation time
    for the 20 pairs: 20.9 s fp32, 8.5 s fp16, 8.0 s bf16.
- **Prediction check:** `PREDICTIONS.md` said fp16 would be identical on at
  least 17 of 20 pairs, with divergences only where the fp32 margin is below
  0.05. **Wrong on both counts.**
- **Why it matters:** the disagreement is far larger than ordinary rounding
  noise. The likely cause is V-011: in half precision the Hugging Face vision
  encoder uses distorted position ids, so it computes a slightly different
  function, not just a noisier one. That is a hypothesis until gate G1 measures
  it. Either way, "token-identical to Hugging Face fp16" is a weaker statement
  of correctness than the plan assumed, and G2 must be read with both
  position-id variants.
- **Action:** G1 and G2 record both variants. No prediction is edited.

## V-015 — vLLM smoke test failed: FlashInfer could not find `ninja`

- **When / where:** 2026-12-26, job 17658300, NVIDIA L40S, vLLM 0.31.0,
  FlashInfer 0.7.0.post1. Ran 2 minutes 40 seconds, exit code 1.
- **Files:** `results/vlm/m0/NVIDIA_L40S/vllm_smoke_attempt1/`.
- **What:** vLLM recognised SmolVLM2, loaded the weights, finished its
  multimodal warm-up and captured its CUDA graphs. It then failed in kernel
  warm-up: FlashInfer compiles its sampling kernel on first use and runs
  `ninja` by bare name (`FileNotFoundError: 'ninja'`). The tool is installed
  in the vLLM environment's `bin`, but the job starts Python by absolute path
  without activating the environment, so that folder is not on `PATH`.
- **Why it matters:** a job-setup mistake of mine, not a vLLM limitation. The
  M0 question (does vLLM serve SmolVLM2 with an image) is still open.
- **Action:** `m0_vllm_smoke.sbatch` and `run_experiment.sh` add the
  environment's `bin` to `PATH` and point FlashInfer's build cache at project
  storage. The smoke test is resubmitted.

## V-016 — M1 text gate: 7 of 8 identical to Hugging Face fp16, 8 of 8 to fp32

- **When / where:** 2026-12-26, job 17666854, NVIDIA L40S, preemptible queue,
  commit `668b94f`. Ran 2 minutes 19 seconds. The job's exit status is FAILED
  because the script's rule is strict token identity.
- **Files:** `results/vlm/m1/NVIDIA_L40S/` (`m1_text_gate_fp16.json`,
  `m1_text_gate_fp32.json`, `m1_text_gate_bf16.json`, `job_17666854.out.txt`).
- **What:** our text path (fp16, paged attention, SmolVLM2 weights through the
  new loader) against Hugging Face `generate`, 8 prompts, up to 64 new tokens:

  | Reference | Identical | First token | Teacher-forced agreement |
  |---|---|---|---|
  | fp16 (the gate) | 7 of 8 | 8 of 8 | 413 of 414 (99.76%) |
  | fp32 | 8 of 8 | 8 of 8 | 412 of 412 (100%) |
  | bf16 | 4 of 8 | 8 of 8 | 441 of 446 (98.88%) |

  The one fp16 disagreement is prompt 3 at step 36, where the Hugging Face
  fp16 model's top two logits are exactly equal (margin 0.0). The two
  implementations broke the tie differently. On that same prompt our output
  equals the Hugging Face fp32 output.
- **Why it matters:** the strict rule in the plan ("matches Hugging Face fp16
  on 8 prompts") is not met, by one exact tie. The plan's fallback rule for
  gate G2 (first token matches on every item, at least 99% teacher-forced
  agreement, every disagreement a near-tie with margin below 0.05) is met, and
  agreement with fp32 is complete. I judge the text path correct and tag
  `vlm-m1` on the fallback rule. **This is a change to the M1 pass rule made
  after seeing the result**, so it is recorded here rather than hidden: the
  rule was defined in the plan before any run, but for G2, not for M1.
- **Also confirmed on real weights:** 32 heads with 32 key-value heads, RoPE
  base 130,000, and the untied output head all work through the existing
  forward pass. Existing profile tests pass on the GPU node (27 passed).

## V-017 — gate G1 passed; the Hugging Face fp16 encoder is confirmed to compute a different function

- **When / where:** 2026-12-26, job 17666855, NVIDIA L40S, preemptible queue,
  commit `668b94f`, transformers 5.17.0. Ran 44 seconds.
- **Files:** `results/vlm/m2/NVIDIA_L40S/` (`g1_encoder.json`,
  `job_17666855.out.txt`).
- **What:** our encoder and connector against Hugging Face
  `get_image_features` on the stashed inputs of the 20 gate pairs (9, 13 and
  17 tiles):
  - fp32: maximum absolute difference 0.0 on every pair (rule: below 1e-4).
    The two computations are independent code but run the same sequence of
    GPU operations on the same weights, so bit equality is possible.
  - fp16, ours given the position ids Hugging Face actually used: minimum
    cosine 1.000000, maximum absolute difference 0.0 (rule: above 0.999).
  - fp16, ours with the correct ids 0 to 728: minimum cosine against the
    Hugging Face fp16 output between 0.29 and 0.53 across pairs (median 0.47).
  - Prompt ids equal the Hugging Face processor's for all 20 pairs.
  - Peak GPU memory for the gate (fp32 and fp16 copies of the model): 11.5 GB.
- **V-011 confirmed on 5.17.0:** the Hugging Face fp16 model uses distorted
  position ids at 560 of 729 positions, for every tile. Measured against the
  Hugging Face **fp32** output, the worst image-token cosine is 0.46 for
  Hugging Face fp16 and 0.9994 for our fp16 encoder with correct ids. So the
  Hugging Face half-precision image vectors are far from the model's real
  ones, and ours are close.
- **Why it matters:** this explains V-014 (fp16 agreed with fp32 on only 9 of
  20 pairs). It also splits "correct" in two. Matching Hugging Face fp16 token
  for token proves our pipeline is wired the same way, but that reference is
  itself degraded. Being faithful to the model means using ids 0 to 728 and
  judging against fp32.
- **Action:** the server keeps ids 0 to 728 as its default (`arange`). Gate G2
  runs both variants: `hf_fp16` against the Hugging Face fp16 reference (same
  wiring), and `arange` judged against fp32. The vLLM arm will need the same
  question asked of it: which ids does vLLM's own SigLIP use in fp16.

## V-018 — gate G2, first run: the pipeline is right, two rules in the gate were wrong

- **When / where:** 2026-12-26, job 17674613, NVIDIA L40S, preemptible queue,
  commit `668b94f`. Ran 1 minute 41 seconds. Exit status FAILED.
- **Files:** `results/vlm/m3/NVIDIA_L40S/attempt1/`.
- **What the run measured** (20 pairs, greedy, up to 64 new tokens, our fp16
  language model with image vectors spliced in through the virtual-id path):

  | Our encoder's position ids | Against | Identical | First token | Notes |
  |---|---|---|---|---|
  | Hugging Face's fp16 ids | Hugging Face fp16 | 19 of 20 | 20 of 20 | teacher-forced 471 of 473 |
  | 0 to 728 (correct) | Hugging Face fp16 | 10 of 20 | 18 of 20 | expected: that reference is degraded (V-017) |
  | 0 to 728 (correct) | Hugging Face fp32 | 17 of 20 | 20 of 20 | computed afterwards from the saved outputs |
  | Hugging Face's fp16 ids | Hugging Face fp32 | 9 of 20 | 18 of 20 | same as Hugging Face fp16 itself (V-014) |

  - The one difference in the first row (p00, step 33) is at a position where
    the Hugging Face fp16 model's top two logits are exactly equal (margin
    0.0). So is the second teacher-forced disagreement (step 51).
  - The three differences in the third row are at fp32 margins 0.0006, 0.0004
    and 0.0069.
  - Shuffled-tiles control: the gate fails on shuffled vectors (6 of 20
    identical, 88% agreement), as it should.
  - Swapped-image control: 18 of 20 outputs changed. The two that did not are
    "How many people are in this image?" asked of two pictures that honestly
    have the same answer (no people; one person).
  - Peak GPU memory 17.1 GB (our model plus the Hugging Face fp32 model used
    for margins).
- **Why the gate said FAIL, and why that was the gate's mistake:**
  1. It judged a disagreement with an fp16 reference by the **fp32** margin
     (0.061 at p00 step 33). But the fp16 reference was itself exactly tied at
     that position, which is the definition of a tie-break difference.
  2. It demanded that **every** swapped image change the output. Two images
     can share an answer.
  3. It never judged the `arange` variant against fp32, which after V-017 is
     the comparison that says whether the server is faithful to the model.
- **Prediction check, second reading:** the M0 prediction (fp16 identical to
  fp32 on at least 17 of 20, divergences only below margin 0.05) was wrong for
  Hugging Face fp16 (V-014) and is **exactly met by our fp16 pipeline with
  correct position ids** (17 of 20; margins 0.0006, 0.0004, 0.0069).
- **Action:** `g2_gate.py` now (a) treats a disagreement as a near-tie when
  the reference's own margin or the fp32 margin is below 0.05, (b) judges each
  variant against fp32 as well, with teacher forcing, (c) passes by default
  only if the `hf_fp16` variant matches the fp16 reference AND the `arange`
  variant matches the fp32 reference, and (d) needs 75% of swapped images to
  change the output. These rule changes were made after seeing the result and
  are recorded here for that reason. The gate is rerun; the first run is kept.

## V-019 — vLLM 0.31.0 serves SmolVLM2 with an image (M0 complete)

- **When / where:** 2026-12-26, job 17674733, NVIDIA L40S, preemptible queue,
  commit `9071105`. Ran 3 minutes 33 seconds; second attempt, after the `PATH`
  fix in V-015.
- **Files:** `results/vlm/m0/NVIDIA_L40S/vllm_smoke/` (`vllm_smoke.json`,
  `server_vllm.log`, `job_17674733.out.txt`).
- **What:** the server became healthy after 192 seconds (this includes
  FlashInfer compiling its sampling kernel for the first time) and answered 4
  of 4 image requests with HTTP 200. Its log says the encoder cache was given
  "a budget of 2048 tokens".
  - Prompt tokens reported by vLLM equal the Hugging Face processor's count on
    all 4 pairs (1097, 1100, 1099, 1099). **The second M0 prediction holds.**
  - Request wall time: 0.54 s for a 64-token answer, about 0.18 s for answers
    of 9 or 10 tokens (first requests, one at a time; not a benchmark).
  - Answer text against the references: p02 equals both. p03 equals the fp32
    reference and not the fp16 one. p00 and p01 equal neither; p01 differs
    from the first token (" A tennis player is playing on a court." against
    " The main object in this image is a tennis player.").
- **Why it matters:** vLLM is a usable comparison arm, which was the open M0
  question. The text differences are a warning for experiment E6: vLLM's image
  path is not numerically the same as Hugging Face's or ours, so a comparison
  between engines must compare speed and token counts, not expect equal text.
  The p03 result suggests vLLM's fp16 encoder does not share the Hugging Face
  fp16 position-id problem, but one pair is not evidence enough to say so.
- **Not established:** why p01 differs from both references. Candidates are a
  different image resize path or sampling defaults; nothing has been measured.
- **M0 done criteria, all met:** reference outputs for 20 pairs in fp32, fp16
  and bf16 (V-014); token counts match, including 1,097 for the 640 x 480
  example (V-010, V-014); vLLM serves one image (this entry).

## V-020 — gate G2 passed on the corrected rules

- **When / where:** 2026-12-26, job 17675891, NVIDIA L40S, preemptible queue,
  commit `99ad155`. Ran 1 minute 58 seconds.
- **Files:** `results/vlm/m3/NVIDIA_L40S/` (`g2_gate.json`,
  `job_17675891.out.txt`); the first run is in `attempt1/`.
- **What:**
  - Same wiring (`hf_fp16` ids against Hugging Face fp16): 19 of 20
    identical, first token 20 of 20, teacher-forced 471 of 473 (99.58%), both
    disagreements at exact ties in the reference. PASS on the fallback rule.
  - Faithful to the model (`arange` ids against Hugging Face fp32): 17 of 20
    identical, first token 20 of 20, teacher-forced 453 of 456 (99.34%), all
    three disagreements near-ties. PASS on the fallback rule.
  - The two cross readings fail, as they should: `hf_fp16` ids against fp32
    (9 of 20, 13 disagreements that are not near-ties) and `arange` ids
    against fp16 (10 of 20, 16 not near-ties).
  - Controls: swapped image changes 18 of 20 outputs; shuffled tiles fail the
    gate.
- **Why it matters:** image vectors travel through virtual ids, batch
  assembly and the embedding override into the language model and produce the
  reference's tokens. The server default (`arange`) is the faithful variant.
- **Not covered by this gate:** the HTTP server, chunked prefill, batching,
  caches and preemption on a GPU. Those are gate G3 (M4) and the GPU tests
  (M5). The CPU versions of plan tests 1 to 6, 9 and 11 pass locally.

## V-021 — gate G3, first run: the server is right end to end, but fp16 output is not invariant at near-ties

- **When / where:** 2026-12-26, job 17676090, NVIDIA L40S, preemptible queue,
  commit `3acdfc6`. Ran 4 minutes 47 seconds. Exit status FAILED.
- **Files:** `results/vlm/m4/NVIDIA_L40S/` (`g3_gate.json`, one server log per
  configuration, `job_17676090.out.txt`).
- **What:** the real HTTP server (image upload, thread-pool preprocessing,
  encode stage, virtual ids, paged attention), 20 image requests and 10 text
  requests per pass, position ids `arange`.
  - Baseline (whole-prompt prefill, caches off, one request at a time) equals
    gate G2's output on 20 of 20 image pairs.
  - Against that baseline, the other configurations are identical on 28 to 30
    of 30 requests:

    | Configuration | Identical | Differing requests |
    |---|---|---|
    | prefill chunk 64 | 28 of 30 | p05, p10 |
    | prefill chunk 512 | 29 of 30 | p05 |
    | batched, chunk 512 | 28 of 30 | p13, text2 |
    | caches on: cold / warm / concurrent | 29 / 30 / 30 | p05 |
    | lazy: cold / warm / concurrent | 29 / 30 / 29 | p05 |
    | tile cap 4, batched | 28 of 30 | p10, text2 |
    | forced preemption (24 preemptions), batched | 29 of 30 | text2 |

  - **Every image difference is at one of three positions**: p05 step 54,
    p10 step 23, p13 step 13. These are exactly the three positions where the
    fp32 top-2 margin is 0.0006, 0.0004 and 0.0069 (V-018), and the differing
    token is the fp32 runner-up or winner.
  - The one text difference (text2, step 18) appears only when requests are
    batched together. No margin was measured for it.
  - 24 forced preemptions with recompute changed no image output.
  - Image cache counters behave: 20 misses with the cache off; 20 misses then
    40 hits with it on. Lazy skips: 0 in every configuration, because an
    image-cache hit is taken before lazy mode is consulted, so **this gate
    does not exercise the lazy path**.
  - Server start-up: 42 s for the first configuration (cold file cache), 9 to
    13 s afterwards.
- **Why it matters:** the plan demanded identical tokens across chunk sizes,
  batching, caches and preemption. That holds everywhere except at near-ties,
  where a different batch shape or chunk boundary changes fp16 rounding in the
  last bit and the argmax flips. The text request shows this is a property of
  the existing fp16 serving path, not of the image work. A bug in chunked
  prefill or cache reuse would not confine itself to the three weakest
  positions out of roughly 800.
- **Action:** the gate's rule becomes "identical, or first differing position
  is a measured near-tie (margin below 0.05)", with the margin measured by the
  gate itself for every differing request, text included. Rule change after
  seeing the result; recorded here for that reason. The first run is kept.

## V-022 — GPU tests, first run: 10 of 11 failed, 9 from the test harness running out of memory

- **When / where:** 2026-12-26, job 17676091, NVIDIA L40S, preemptible queue,
  commit `3acdfc6`. Ran 1 minute 28 seconds.
- **Files:** `results/vlm/m5/NVIDIA_L40S/` (`test_mm_gpu.log`,
  `test_mm_gpu.xml`, `test_mm_cpu.xml`, `job_17676091.out.txt`).
- **What:** `tests/test_mm_gpu.py`: 1 passed, 10 failed. Nine failures are
  `CUDA out of memory` while building a new key-value pool: each test builds
  its own scheduler stack with a full-size pool and earlier stacks are not
  released, so 43.7 GB was in use by the third test. One failure
  (`test_image_changes_the_answer`) is an assertion that two outputs differ
  when they were equal; not yet diagnosed. The CPU multimodal tests pass on
  the GPU node (197 passed).
- **Why it matters:** the failures say nothing yet about the cache or
  preemption logic; the tests never got to run.
- **Action:** size the test pools to what the tests need, release each stack,
  diagnose the one assertion, rerun.

## V-023 — corrected rules for gate G3 and the GPU tests, before their second run

- **When / where:** 2026-12-26, development Mac. No GPU run yet.
- **What changed, check code only (nothing under `serving/`):**
  - Gate G3 passes when (1) every request in every configuration equals the
    baseline or first differs at a measured near-tie, (2) the baseline equals
    gate G2's output exactly, (3) a preemption happened, and (4) a lazy skip
    happened. A near-tie needs our own fp16 top-2 margin at that position to
    be below 0.05 **and** both disputed tokens to be our top two. The gate
    measures this itself after all servers have exited, for text and image
    requests. A missing answer, an unmeasurable position or a rebuilt prompt
    of the wrong length is a failure. The strict count stays in the artifact.
  - New configuration `lazy_no_image_cache` (prefix cache on, lazy on, image
    cache budget 0), the only arrangement in which lazy mode is consulted.
  - GPU tests: pools sized per test (0.4 to 6.1 GiB, down from 12.3 GiB each),
    released deterministically; comparisons labelled strict (equal shapes) or
    near-tie (shapes differ by design), using the gate's own rule.
  - `test_image_changes_the_answer` was a weak test, not a server bug: its
    two "images" were uniform noise, and the model described both as " The
    image is a completely black". Every equality test in that file could have
    passed with a cache that mixed images up. The tests now use ten distinct
    synthetic scenes and three controls (405 spliced rows, first-step logits
    move between images, at least 5 distinct descriptions).
- **Why it matters:** these rules were written after the first runs. The open
  risks are named in advance: the text request `text2` at step 18 has no
  measured margin, and if it is not a near-tie the gate fails and batching
  has a real problem.

## V-024 — gate G3 passes on its second run; GPU tests 10 of 12, two stopped by a test precondition

- **When / where:** 2026-12-26, preemptible queue, NVIDIA L40S, commit `2566864`.
  Jobs 17676645 (gate G3) and 17676646 (GPU tests).
- **Gate G3: PASS** (`results/vlm/m4/NVIDIA_L40S/g3_gate.json`).
  - Nine configurations, 30 requests per pass (20 image, 10 text). Every
    request is identical to the baseline or first differs at a measured
    near-tie; none differs at a position that is not a near-tie.
  - Three distinct differing positions, each measured in process after the
    servers exited: `p05` step 54 margin 0.0, `p10` step 23 margin 0.0,
    `text2` step 18 margin 0.01562. In all three the disputed tokens are our
    top two. The open risk named in V-023 (`text2` under batching) is
    therefore a near-tie, not a batching fault.
  - `p13` step 13, which differed in the first run (V-021), did not differ
    in this run. Which near-ties flip is not stable from run to run.
  - Baseline equals gate G2's output on 20 of 20. Preemptions forced: 10.
    Lazy skips in `lazy_no_image_cache`: 38.
- **GPU tests: 10 passed, 2 failed** (`results/vlm/m5/NVIDIA_L40S/attempt2/`).
  - Passed: 200 random requests with every cache on were all identical to
    the clean run (0 near-ties needed; image cache 98 hits, 98 misses, 21
    evictions; 490 tiles encoded where 1,000 would be without caches). The
    ten synthetic scenes got 9 distinct descriptions. Caches on and off,
    eviction then re-encode, and forced preemption all passed.
  - Encoder alone versus inside a batch of 10 tiles: not bitwise equal,
    minimum cosine 1.000000, maximum absolute difference 0.01562. So an
    image-cache hit can differ from a fresh batched encode in the last bit.
  - Failed: both variants of the lazy-mode test, on their own precondition.
    The test needs its question to be at least 32 tokens (two 16-token
    blocks) and it tokenized to 30. No server code ran.
- **Mishap:** the precondition was never checked locally because the test
  needs the real tokenizer, which the development Mac does not have.
- **Action:** lengthened the question; rerun the GPU tests. Added
  `scripts/vlm/text_throughput.py` and `m4_text_throughput.sbatch` for the
  second M4 criterion (text-only throughput within 2% of commit `6503ec8`,
  the last one before the VLM work), measured on Llama-3.2-3B-Instruct.

## V-025 — dry runs of experiments E1 to E6 write valid artifacts

- **When / where:** 2026-12-26, development Mac, commit `4a0b388`, no GPU.
  `python3 bench/run_vlm.py all --dry-run --out results/vlm/dryrun --tag local`
  for our engine, and `E1,E2,E6 --engine vllm --dry-run` for the vLLM arm.
- **Result:** both exit 0; 127 point files under `results/vlm/dryrun/`.
- **What this does and does not show:** the dry run uses an in-process stub
  server and generated images. It checks the workload generator, the point
  list, the artifact format and the resume logic. It does not check that the
  real server starts with each experiment's settings, and its timings mean
  nothing. The first real job (E1) is the first test of the launch path.
- **Order of events:** `docs/vlm/PREDICTIONS.md` was committed at `5b1a0b6`,
  before any measured experiment run.

## V-026 — GPU tests pass 12 of 12; text-only throughput unchanged; M4 and M5 criteria met

- **When / where:** 2026-12-26, preemptible queue, NVIDIA L40S, commit `4a0b388`.
  Jobs 17680304 (GPU tests) and 17680305 (text throughput).
- **GPU tests:** 12 passed, including both lazy-mode variants that stopped on
  a precondition in V-024. 200 random requests again all identical to the
  clean run. CPU multimodal tests on the GPU node: 197 passed.
  Files: `results/vlm/m5/NVIDIA_L40S/`.
- **Text-only throughput:** Llama-3.2-3B-Instruct, 16 closed-loop clients,
  192 requests of 128 output tokens, three alternating rounds.
  Pre-VLM commit `6503ec8`: 178.2, 178.6, 178.2 tokens/s. This commit:
  178.4, 178.5, 177.8. Ratio of medians 1.0009; criterion was at least 0.98.
  Every run produced the same token counts and no errors.
  File: `results/vlm/m4/NVIDIA_L40S/text_throughput.json`.
- **Caveat on that number:** 178 tokens/s for 16 streams is about 90 ms per
  decode step, which is slow. The `vlm` environment has no FlashInfer, so the
  server uses the pure-PyTorch paged backend. The comparison is fair (both
  trees use the same backend) but it is a regression check on this backend
  only, not a statement about the FlashInfer path, and absolute throughput
  in experiments E1 to E6 will be low for the same reason.
- **Mishap:** on the cluster's gates clone I moved `results/vlm/m4` and `m5` aside
  before pulling although they held tracked files; restored with
  `git checkout`. No data lost (the raw copies are in scratch).

## V-027 — FlashInfer added to the `vlm` environment; gate G3 on it fails only on the strict tie to G2

- **When / where:** 2026-12-26, preemptible queue, NVIDIA L40S, commit `d9192d0`,
  job 17683124. Files: `results/vlm/m4/NVIDIA_L40S/flashinfer_attempt1/`.
- **Why:** V-026 showed the server was on the PyTorch fallback backend. The
  plan says benchmarks wait for FlashInfer. Installed the pinned
  `flashinfer-python==0.6.16` into the `vlm` environment (it added packages
  and left torch 2.13.0 unchanged; freeze in
  `results/vlm/_env/pip_freeze_vlm_flashinfer.txt`). No job was using the
  environment. Experiment jobs now set `SERVING_REQUIRE_FLASHINFER=1`.
- **Result:** the server starts on `FlashInferBackend` and its kernels build.
  Invariance holds in all nine configurations: every difference from the
  baseline is a measured near-tie (four positions: `p05`@54, `p10`@23,
  `p13`@13 at margin 0.0, `text2`@18 at 0.01562). 12 preemptions, 38 lazy
  skips. The gate still reported FAIL, because its second condition demands
  that the baseline equal gate G2's output exactly, and the FlashInfer
  baseline differs from G2 on one pair: `p05` at step 54, tokens 28 and 2537,
  the exact tie already measured at margin 0.0.
- **Reading:** G2 ran in process on the PyTorch backend. A different
  attention kernel rounds differently, so an exact tie can fall the other
  way. Demanding strict equality across backends was a rule fault.
- **Action (rule changed after seeing the result):** `g3_gate.py` gets
  `--g2-rule near_tie`, off by default, which accepts a baseline-versus-G2
  difference only at a measured near-tie under the same rule as every other
  difference. The strict count stays in the artifact. Rerun with it.

## V-028 — gate G3 passes on FlashInfer; experiment E1 ran (our engine)

- **When / where:** 2026-12-26, preemptible queue, NVIDIA L40S, commit `1ce118d`.
  Jobs 17683762 (gate G3, `G2_RULE=near_tie`) and 17683766 (E1).
- **Gate G3 on FlashInfer: PASS.** Baseline versus G2: 19 of 20 identical, the
  one difference (`p05` step 54) accepted as a measured near-tie, none
  rejected. Files: `results/vlm/m4/NVIDIA_L40S/flashinfer/`.
- **E1:** all 11 points complete and valid in 3.5 minutes of job time, on
  `FlashInferBackend`. Files: `results/vlm/E1/NVIDIA_L40S/ours-mm/`.
  First readings, to be analysed properly in the write-up:
  - Prompt tokens: 384-pixel edge 103 to 109; 768: 437 to 443; 1152: 608 to
    610 or 853 to 857; 1536: 1,105 to 1,109 or 1,435 to 1,440 (the two groups
    are the 13-tile and 17-tile grids).
  - One 17-tile request at edge 1536: preprocess 22 ms, encode 91 ms,
    prefill 52 ms, 64 decoded tokens 812 ms.
  - Legibility at 81 image tokens (edge 384): exact match 15% at 12-pixel
    text, 70% at 16, 95% at 24 and 32, 100% at 48.
- **Note:** this was the first launch of the real server from the experiment
  runner. It worked without changes.

## V-029 — E4 and E6 invalid: two jobs on one node shared a server port

- **When / where:** 2026-12-26, preemptible queue, NVIDIA L40S, commit `1ce118d`.
  Jobs 17684244 (E2), 17684245 (E3), 17684246 (E4), 17684247 (E5),
  17684248 (E6), submitted together.
- **What happened:** E4 (14:25:53 to 14:53:50 UTC) and E6 (14:40:51 to
  14:49:53) were placed on the same node, `atl1-1-03-004-29-0`, on different
  GPUs. Both used port 8021. E6's servers (ours, then vLLM) failed with
  `OSError: [Errno 98] Address already in use`. The runner's health check was
  answered by E4's server, so the runner went on, and E6's requests were
  served by E4's server while E4 was measuring.
- **How it was caught:** E6's vLLM arm reported failed points; its server log
  held the bind error while "completed" requests were still being counted.
- **Damage:** all of E6 (both arms) and all of E4 are invalid. Kept, not
  quotable, in `results/vlm/invalid_shared_port/`. E2, E3 and E5 did not
  overlap any other job on their node (E3 ended 14:25:17 before E4 started on
  the same node; E2 ended 14:39:01 before E5 started on its node) and their
  server logs hold no bind error. E1 and the gates ran on other ports.
- **Mishap, mine:** I submitted five jobs at once with a fixed default port.
  The harness trusted a health check on a port without checking that its own
  process was the one answering.
- **Fix:** (1) `run_experiment.sh` derives the port from the job id.
  (2) `bench/run_vlm.py` refuses to start a server when the port already
  accepts connections. (3) It checks that its own server process is alive
  after the health check and after every point, and does not write a point
  measured while it was not. Rerun E4 and E6.

## V-030 — first E2 and E3 runs: steady-state check fails at low rates, and no image mix saturates

- **When / where:** 2026-12-26, preemptible queue, NVIDIA L40S, commit `1ce118d`,
  jobs 17684244 (E2) and 17684245 (E3). Files moved to
  `results/vlm/short_window/`.
- **What was seen:** every request completed in every point, but 16 of 22 E2
  points and all 12 E3 points are marked not valid: "in-flight count trends
  across the window".
- **Cause, checked:** not a server slowdown. Mean request time per 15-second
  slice is flat (text at 16 requests/s: 2,066, 2,106, 2,113, 2,128, 2,134,
  2,074 ms). The arrivals per slice are not (text at 4 requests/s: 39, 54, 50,
  52, 60, 40). With about 6 requests in flight, a 60-second window is too
  short for the trend test to tell Poisson noise from a ramp.
- **Second fault, in my placeholder rates:** text saturates between 16 and 32
  requests/s (median time to first token 92 ms at 16, 7,852 ms at 32). No
  image mix saturated: 100% images at 4 requests/s still had a median time to
  first token of 372 ms. So the first run cannot answer E2's question about
  sustainable rate.
- **Observation, not yet explained:** the gap between tokens is about 13 ms
  for a lone request (E1) and about 27 ms as soon as a few requests overlap,
  then only 31 ms at 33 in flight. Something doubles the step time between
  one and a few concurrent requests. Existing-server behaviour, outside this
  project's scope; noted for the write-up.
- **Action:** open-loop window 150 s (warm-up 20 s). Rates raised so each
  series brackets its saturation point: text 8 to 32; 10% images 4 to 24;
  25% 2 to 16; 50% 1 to 12; 100% 1 to 8; E3 2, 4, 8; E4 2 to 12; E6 2 and 8.
  The predictions file is unchanged; rates are run parameters, not
  predictions. Rerun E2, E3 and the open-loop points of E4 and E6.

## V-031 — first E5 run: a prefix-cache hit still runs the encoder unless lazy mode is on

- **When / where:** 2026-12-26, preemptible queue, NVIDIA L40S, commit `1ce118d`,
  job 17684247. Files: `results/vlm/E5/NVIDIA_L40S/ours-mm/`. All six points
  valid.
- **Same image, new question, image first:** the repeat reuses 1,072 of 1,107
  prompt tokens (predicted about 1,083; reuse is in whole 16-token blocks, 67
  of them). Prefill falls from 51.6 ms to 14.5 ms. But the encoder still runs
  (70 ms) and so does preprocessing (21 ms), so time to first token only
  falls from 150 ms to 113 ms.
- **Question first, image last:** 0 tokens reused, as predicted.
- **New image after a shared system prompt:** 208 tokens reused, not the
  predicted 192. The system prompt with its template is longer than 200
  tokens; 208 is 13 whole blocks.
- **Four-turn chat:** follow-up turns reuse 1,229 of 1,290, 1,301 of 1,376 and
  1,379 of 1,460 tokens (95.3%, 94.5%, 94.5%; predicted at least 95%). Time
  to first token stays near 138 ms against 150 ms for the first turn, again
  because the image is encoded on every turn.
- **Head to head, 1,000 requests over a Zipf-popular set, 4 GiB each:** the
  image cache held all 283 distinct images in 1.25 GB, hit on all 717
  repeats, and cut median time to first token on repeats to 54 ms. The prefix
  cache reused 39.5% of prompt tokens with 42,356 block evictions, and its
  repeats still had a median of 143 ms.
- **Reading:** the plan's lesson ("a prefix hit skips both the encoder and
  prefill") is only true with lazy mode, which is off by default. The first
  E5 design never turned it on, so it could not show that case.
- **Action:** E5 gets three lazy-mode points (`chat_lazy`,
  `image_first_newq_lazy`, `h2h_prefix_lazy`). Added after seeing results;
  the existing points and their files are unchanged.

## V-032 — reruns: two experiments ran out of images, and vLLM refused the image-size points

- **When / where:** 2026-12-27, preemptible queue, NVIDIA L40S, commit `19558f6`
  (E2, E3, E4, E6) and `6a55922` (E5). Jobs 17696619 (E2), 17696620 (E3),
  17696621 (E4), 17696622 (E6), 17696677 (E5), and 17717902 (E2's automatic
  continuation). No server log contains a bind error; every job had its own
  port.
- **Outcome by job:** E3 and E5 finished. E2 finished 17 of 22 points inside
  its one-hour job and resubmitted itself. E4, E6 and the E2 continuation
  exited with an error.
- **Mishap 1, too few images.** The workload generator stopped with "workload
  needs more than the 1000 images in the manifest". A 150-second window plus
  warm-up at 8 requests per second sends about 1,380 requests, and a point
  where every request carries a new image needs that many distinct images.
  The list has 1,000. This was caused by V-030's longer windows and was not
  caught because the dry run uses a stub that never draws images. Hit by E4
  at `budget2g_hit0_r8` and by E2 at `img50_r12`.
- **Mishap 2, vLLM flag.** In E6, vLLM answered HTTP 400 to all four
  image-size points: "Per-request mm_processor_kwargs are disabled by
  default". vLLM 0.31 only accepts a per-request image size when started with
  `--trust-request-mm-kwargs`. This answers the open question from V-028:
  vLLM does accept the `longest_edge` override, but only with that flag.
- **Fixes (commit `e4845cf`):** the `vllm-mm` arm passes
  `--trust-request-mm-kwargs`. `make_manifest.py --all` writes
  `bench/vlm/manifest_coco_all.json` with all 5,000 COCO val2017 images, and
  `run_experiment.sh` takes `MANIFEST`. The 1,000-image list and the gate
  pairs are untouched, so the gates and E1, E3, E5 keep their exact inputs.
- **Reruns submitted:** E2 remaining points (17738103) and all of E4
  (17738104) on the 5,000-image list; all of E6, both engines in one job
  (17738105), on the 1,000-image list. E2 therefore mixes two image lists:
  the 17 points already done drew from 1,000 images, the last five draw from
  5,000. Both are random COCO samples; the write-up must say so.
- **Files:** partial E4 and the failed E2 continuation log in
  `results/vlm/small_manifest/`; the first paired E6 in
  `results/vlm/vllm_flag_missing/`.
- **Housekeeping:** job logs carried the cluster account name in the Slurm
  epilogue. It is now replaced with `ACCOUNT` in every file under
  `results/vlm/`, including logs committed earlier. Earlier commits still
  contain it in history.

## V-033 — E5 complete: lazy mode removes the encoder from chat follow-ups, and almost never from "same image, new question"

- **When / where:** job 17696677, commit `6a55922`. All nine points valid and
  all from this one job. Files: `results/vlm/E5/NVIDIA_L40S/ours-mm/`. The
  first run's six points are kept in `run1_17684247/` and agree with these.
- **Chat follow-ups.** With lazy mode the follow-up turns skip preprocessing
  and the encoder entirely (0 tiles encoded, 30 skips for 30 follow-up
  turns). Median time to first token over all turns is 33.1 ms with lazy mode
  against 135.8 ms without. First turns are unchanged (146 ms).
- **Same image, new question, image first.** Lazy mode changes nothing:
  repeats have a median time to first token of 112.9 ms against 111.2 ms
  without it, and the median repeat still encodes 13 tiles. The prefix cache
  does reuse 1,072 of 1,107 tokens in both.
- **Head to head (1,000 requests, Zipf-popular images, 4 GiB).** Lazy mode
  skipped the encoder 5 times in 1,000 requests. Median time to first token
  on repeats: prefix cache 141.0 ms, prefix cache with lazy mode 140.9 ms,
  image cache 53.2 ms.
- **Reading.** Lazy mode only skips the encoder when the reusable prefix
  extends a full 16-token block past the end of the image (design rule from
  M4). A chat follow-up shares the whole first turn, so the rule holds. A new
  question about the same image diverges a few tokens after the image, so
  whether a block boundary falls in that gap is luck of alignment. I have not
  traced individual requests to confirm this is the only cause; the skip
  counters (30 of 30, about 0 of 20, 5 of 717) are what the claim rests on.
- **Consequence for the plan's question "which cache saves more".** For
  repeated images with different questions, the image cache is the one that
  works: it cuts time to first token by about 93 ms (the encoder and
  preprocessing). The prefix cache cuts about 35 ms of prefill and, even with
  lazy mode, almost never avoids the encoder. For chats the prefix cache with
  lazy mode avoids both.

## V-034 — E2 and E3 reruns with 150-second windows

- **When / where:** jobs 17696619 (E2, 17 of 22 points) and 17696620 (E3, 12
  of 12), commit `19558f6`. Files: `results/vlm/E2`, `results/vlm/E3`.
- **Validity.** Points at 4 requests per second and above pass the
  steady-state check unless they are overloaded. Points at 1 and 2 requests
  per second still fail it ("in-flight count trends"), with every request
  completed and low latency. At those rates only two to five requests are in
  flight, so the count is too small and noisy for the trend test. They are
  reported as measured and flagged; they are not saturation evidence.
- **E2, where each mix saturates (median time to first token).** Text only:
  96 ms at 24 per second, 16.6 s at 32. 10% images: 102 ms at 16, 12.4 s at
  24. 25% images: 187 ms at 12, 6.2 s at 16. 50% images: 227 ms at 4, 290 ms
  at 8 (flagged not steady), 12 per second not yet run. 100% images not yet
  run.
- **E3, tile cap at 25% images, 8 requests per second.** The cap trades image
  latency for smoother text streaming, as designed. Text requests' worst gap
  between tokens (99th percentile): 121 ms with no cap, 119 ms at cap 13, 87
  ms at cap 4, 60 ms at cap 1. Image requests' median time to first token:
  314 ms, 329 ms, 410 ms, 678 ms. A cap of 13 equals one typical image and
  changes nothing.
- **Still unexplained (also in V-030).** A text request's median time to
  first token is 17.6 ms alone (E6 `text50`) but about 80 ms as soon as the
  server has a few requests in flight, well below saturation, and the gap
  between tokens goes from 13 ms to about 27 ms.

## V-035 — first E6 comparison: vLLM is clearly faster on this model (preliminary)

- **When / where:** job 17696622, both engines back to back on one L40S.
  Files: `results/vlm/vllm_flag_missing/E6`. Only the points that do not need
  the missing flag are usable; the paired rerun (17738105) supersedes this.
- **One request at a time, text only:** median time to first token 17.6 ms
  ours, 12.6 ms vLLM. Median time per output token 12.9 ms ours, 5.3 ms vLLM.
- **25% images at 8 requests per second (both valid):** median time to first
  token 101 ms ours, 23 ms vLLM; for image requests 307 ms ours, 144 ms vLLM.
  Median time per output token 35.5 ms ours, 7.0 ms vLLM.
- **Reading.** vLLM generates tokens about 2.4 times faster alone and about 5
  times faster under this load. The plan expected vLLM to win on raw speed
  (compiled graphs for decode, which are out of scope here); the size of the
  gap under load is larger than a per-step difference explains and matches
  the unexplained slowdown in V-034.

## V-036 — server defect: under overload the encoder ran ahead of prefill and the GPU ran out of memory

- **When / where:** 2026-12-27, preemptible queue, NVIDIA L40S (44.5 GiB), commit
  `e4845cf`, jobs 17738103 (E2) and 17738104 (E4). Files:
  `results/vlm/encoder_oom/`.
- **Symptom.** E2 `img50_r12` (half the requests carry a new image, 12
  requests per second) completed 1,093 of 2,129 requests; E4
  `budget2g_hit0_r12` completed 528 of 2,129. The rest failed with "replica
  stopped: OutOfMemoryError: CUDA out of memory. Tried to allocate 192.00
  MiB", raised in `siglip.encode_tiles`. The process had 43.05 GiB allocated.
- **Cause.** Two stages share one GPU and only one of them had a limit.
  Admission to prefill is limited by free KV blocks. The encode stage was
  limited by nothing: with no tile cap it encoded for every queued request as
  soon as its pixels arrived. Each encoded image (1,053 rows of 2,048 fp16
  values, 4.3 MB) then stayed on the device until its request reached
  prefill. The queue may hold 1,024 requests, so up to about 4.4 GiB of
  vectors could pile up. Start-up sized the KV pool to fill the device after
  reserving only the encoder weights, one encoder call's activations and the
  image cache budget. The pile-up was reserved nowhere. With the image cache
  on, pinned entries plus refused inserts go past its budget in the same way.
- **Why no gate caught it.** The gates check that outputs do not change. None
  of them overloads the server with new images for minutes; the E2 and E4
  rates that do were added in V-030.
- **Fix (commit `96aed84`).** `SchedulerConfig.max_encode_ahead_tokens`: the
  encoder does not start work for another request while requests that have
  not reached prefill already hold that many image tokens. Work already
  started for a request always continues, so nothing can stall, and text
  requests are unaffected. The server sets it from
  `SERVING_ENCODE_AHEAD_BYTES` (default 512 MiB, about 119 thirteen-tile
  images) and reserves that plus one running batch of seventeen-tile images
  when sizing the KV pool. Held-back requests wait in host memory with their
  pixels, as queued requests already did. New metrics:
  `encode_ahead_tokens`, `encode_ahead_deferrals_total`.
- **Tests:** `tests/test_mm_encode_ahead.py`, 9 tests: without a bound the
  queue holds nearly every request's vectors; with it the bound holds and
  every output is unchanged, with and without image cache and tile cap; a
  request larger than the bound and a two-image request still finish. Local
  suite 1,485 passed, 90 skipped.
- **Runner defect found with it.** After the engine died the HTTP process
  stayed up, so the runner's liveness check passed, later points got HTTP 503
  on every request, and the runner labelled the series "saturated". The
  runner now recognises "replica stopped", marks the point invalid with that
  reason, and restarts the server for the remaining points.
- **Consequences for results.** `serving/**` changed, so the HTTP invariance
  gate (job 17740013) and the GPU tests (17740014) are rerun. E4 is rerun in
  full (17740016). E2's last five points are rerun (17740015); its 17 earlier
  points were measured on the server before the fix, none of them with a
  queue deep enough to reach the bound. E1, E3, E5 and E6 ran well below
  overload. The reservation shrinks the KV pool by about 0.9 GiB, which the
  write-up must mention next to E2's saturation rates.
- **Not verified:** that 512 MiB is a good default. It is a guess that keeps
  about four batches of images ready.

## V-037 — E6 complete: vLLM matches us on time to first token for one image and is 2.4 times faster at generating

- **When / where:** job 17738105, commit `e4845cf`, both engines back to back
  on one L40S (`atl1-1-01-002-6-0`), 1,000-image list. Files:
  `results/vlm/E6/NVIDIA_L40S/{ours-mm,vllm-mm}/`. 12 of 14 points valid; the
  two 2-requests-per-second points carry the low-rate steady-state flag
  (V-034). No bind errors.
- **One request at a time, median time to first token by image size (ours /
  vLLM):** text only 18.4 / 14.3 ms; longest edge 384: 37.5 / 37.4 ms; 768:
  67.7 / 65.3 ms; 1152: 135.2 / 111.0 ms; 1536: 165.2 / 143.8 ms. Both
  engines report the same prompt lengths (108, 442, 857 and 1,108 tokens at
  the median), so both apply the size override the same way.
- **Median time per output token, one request at a time:** 13.1 to 14.7 ms
  ours, 5.3 to 6.0 ms vLLM.
- **25% images at 8 requests per second:** median time to first token 108 ms
  ours, 24 ms vLLM (text requests 95 / 22 ms, image requests 323 / 151 ms).
  Median time per output token 37.4 / 7.1 ms. Median end-to-end 2,533 / 492
  ms.
- **Reading.** The image path itself (preprocess, encode, prefill) costs about
  the same in both engines for small images and is 15 to 20% slower in ours
  for large ones. The large gap is in token generation, and it widens under
  load. Compiled decode graphs, which the plan put out of scope, are the
  expected reason for the single-request gap. The extra slowdown under load
  is the unexplained effect noted in V-030 and V-034.

## V-038 — The encode-ahead bound holds on the GPU: gate and tests pass, and the server survives the loads that killed it

- **When / where:** jobs 17740013 (G3 gate), 17740014 (GPU tests), 17740015
  (E2) and 17740016 with its continuation 17742014 (E4), commit `8071fe7`,
  one L40S, FlashInfer backend. Files:
  `results/vlm/m4/NVIDIA_L40S/encode_ahead/`,
  `results/vlm/m5/NVIDIA_L40S/encode_ahead/`.
- **G3 gate:** pass under the near-tie rule (`invariance_pass: true`,
  `preemption_forced: true`, `lazy_exercised: true` with 38 lazy skips).
  `strict_invariance_pass` is false, as in every earlier G3 run (V-025).
- **GPU tests:** 12 passed in 71 s.
- **The two loads that ran the GPU out of memory in V-036 now complete.**
  E2 `img50_r12` and E4 `budget2g_hit0_r12` both ran to the end with the
  engine alive. No server log contains "out of memory", a traceback, or
  "Address already in use". The bound was active: 2,145 and 2,300 deferrals
  during those two points. The server reports 126,765 encoded tokens held
  ahead after the E4 point, against a bound of 131,072 tokens (512 MiB).
- **Cost of the fix:** the key-value pool is 11,759 blocks with the new
  reservation.
- **Under overload the server now sheds instead of dying.** At
  `budget2g_hit0_r12` (12 new images per second, about three times what the
  server can sustain) 1,024 of 1,821 requests completed, 707 hit the client's
  120 s timeout and 180 were refused with HTTP 429 `queue_full`.

## V-039 — E2 and E4 complete

- **Files:** `results/vlm/E2/NVIDIA_L40S/ours-mm/` (23 points; the first 17
  from job 17696619 on the server before the encode-ahead bound, the last 6
  from job 17740015 after it and on the 5,000-image list),
  `results/vlm/E4/NVIDIA_L40S/ours-mm/` (22 points, all after the fix, all on
  the 5,000-image list).
- **Validity.** Points at 1 and 2 requests per second fail the steady-state
  check although every request completes (the low-rate flag of V-034).
  Points above the sustainable rate fail it because the queue grows, which is
  what the check is for. Both kinds are kept and labelled.
- **E2, every request carries a new image:** median time to first token
  268 ms at 1 request per second, 290 ms at 2, 419 ms at 4 (valid), 1.5 s at
  6 (queue growing), 34 s at 8. The sustainable rate is between 4 and 6.
- **E2, half the requests carry an image, 12 per second:** saturated, median
  time to first token 24 s for both kinds of request.
- **E2 sustainable rate by image share (last good rate / first bad rate):**
  text only 24 / 32; 10% images 16 / 24; 25% 12 / 16; 50% 8 / 12; 100% 4 / 6.
- **E4, one request at a time (probes), median time to first token by share
  of requests that repeat an image:** 0%: 161.5 ms; 25%: 157.0; 50%: 105.3;
  75%: 55.0; 95%: 54.2. A median flips from the miss value to the hit value
  once more than half the requests hit, so the means are the fairer measure
  for the write-up.
- **E4 under load, median time to first token (2 GiB cache):**

  | Repeat share | 4 req/s | 8 req/s | 12 req/s |
  |---|---|---|---|
  | 0% | 425 ms | 32.8 s (saturated) | 72.4 s (shedding) |
  | 50% | 281 ms | 882 ms | 46.0 s (saturated) |
  | 95% | 150 ms | 183 ms | 1.2 s (queue growing) |

- **E4, 64 MiB cache at 95% repeats:** 137 ms at 4, 178 ms at 8, 1.0 s at 12.
  This matches the 2 GiB cache. The repeated images come from a set of 10,
  about 43 MB of vectors, so they fit in 64 MiB. The experiment therefore
  does not show the effect of a cache that is too small for its popular set.
- **Reading.** At 8 requests per second a 50% repeat share turns a saturated
  server into a working one, and 95% makes time to first token close to that
  of a lightly loaded server. Even at 95% repeats the server does not sustain
  12 image requests per second, because the language model still prefills
  about 1,100 tokens per request (the prefix cache is off in E4).

## V-040 — M7 analysis: predictions scored, summary tables generated, two loose ends

- **What:** `scripts/vlm/summarize.py` builds `results/vlm/SUMMARY.md` from
  the committed artifacts. `docs/vlm/WRITEUP.md` quotes that file, or a
  finding where it says so. `docs/vlm/PREDICTIONS.md` is unedited (same
  SHA-256 as recorded in every artifact's `prediction.file_sha256`).
- **Predictions that were wrong:** fp16 against fp32 agreement (9 of 20, not
  17; V-014); CPU preprocessing as the largest or second-largest stage (it is
  the smallest: 21 of 148 ms); the prefix cache saving more per hit than the
  image cache (35 ms against about 90 ms unless lazy mode applies; V-033);
  192 positions reused after the system prompt (208; V-031).
- **Predictions not settled by the rate grid:** the 50% image sustainable rate
  being under a third of text-only (ratio between a quarter and a half); the
  1.5 to 2.5 times throughput gain at 95% image-cache hits (between 1.3 and 3
  times). Not tested: vLLM at saturation.
- **Predictions that held:** token counts; encoder time linear in tiles (about
  5.7 ms per tile); time to first token 8.4 times a text request's; text
  token-gap doubling at 25% images (it quadruples); tile caps trading text
  smoothness for image latency; a hit removing 65% of image time to first
  token; 64 MB enough for 10 images; zero reuse with the question first;
  image time to first token within 30% of vLLM at low load (worst case 22%).
- **Loose end 1, measured here:** in `E5/.../h2h_prefix.json`, the 409 repeat
  requests with more than 1,000 cached tokens have a median time to first
  token of 136.4 ms (mean prefill 14.4 ms, mean encode 72.2 ms). In
  `image_first_newq.json` repeats with the same reuse and the same stage
  times have a median of 111.2 ms. The 25 ms difference is not in any
  recorded stage. Not explained.
- **Loose end 2:** E1 encode time at the default size is 1.46 times prefill,
  just under the predicted 1.5 to 2.5. E1's default-size point mixes 13-tile
  and 17-tile photos.
- **Correction to V-038:** it cites V-025 for earlier strict-rule G3 results.
  The right entries are V-021 and V-027.

## V-041 — CI had been red since M2: two encoder tests ran against a newer transformers than the project supports

- **What:** the `test-cpu` job failed on every push from the M2 encoder work
  onward. I did not look at CI status until asked on 2026-12-27, so twelve or
  more commits went out with a red mark. The last green run was `2021d6c`.
- **Failures:** `tests/test_siglip.py::test_matches_a_random_hugging_face_model`
  (`get_image_features` returns a list) and
  `::test_hf_position_ids_reproduce_the_reference` (fp16 position ids differ).
  Everything else passed: 1,484 passed, 2 failed.
- **Cause:** the engine submodule depends on `transformers` with no upper
  bound, so CI installed 5.27.1. Both tests compare our encoder with Hugging
  Face's SmolVLM code, whose behaviour changed after the 5.10.4 to 5.17 window
  that the `vlm` extra declares. The tests pass on 5.10.1 (my laptop) and on
  5.17.0 (checked in a fresh virtual environment, 22 passed; also the cluster
  version).
- **Fix:** CI now installs `transformers>=5.10.4,<5.18`, the declared window.
- **Not done:** making the encoder comparison work on transformers 5.18 and
  later. The position-id test in particular encodes a quirk of the older
  releases (V-011), so newer releases may have fixed the quirk itself.
- **Lesson:** check CI after the first push of each milestone, not at the end.
