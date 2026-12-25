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
  install torchvision. The processor check moved from the Mac to PACE.

## V-005 — PACE unreachable at the start of M0

- **When / where:** 2026-12-25, development Mac.
- **What:** `ssh pace` timed out. The Georgia Tech VPN was not connected.
- **Why it matters:** every M0 step that needs the cluster (environment,
  downloads, reference job, vLLM smoke test) waits on it.
- **Action:** all M0 scripts were written and committed first, so the cluster
  steps can run as soon as the VPN is up.
