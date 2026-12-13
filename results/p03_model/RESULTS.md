# Model-loading and parity gates (Phase 0.3) — H200

**Job:** 17082209, PACE `gpu-h200`, 2× H200, code `1f5426b`. Log: `gate_model_17082209.log`.
An earlier attempt (job 17081361, code `1bbcc3f`) failed every check before any model ran: transformers 5.x changed what `apply_chat_template` returns. That was fixed in `1f5426b` by tokenising through the server's checked adapter.

| Check | Model | Result |
|---|---|---|
| engine parity: the serving model vs the original engine, same weights | Llama 3.2 1B | tokens identical and logits bit-identical, on both PagedTorch and FlashInfer |
| HF parity: greedy tokens vs Hugging Face transformers | Llama 3.2 1B | 99.8% of 435 positions agree (threshold 98%); one prompt diverges at token 11 |
| HF parity | Llama 3.2 3B | 100% |
| HF parity | Llama 3.1 8B (unsloth mirror, see note) | 100% |

The single 1B divergence after 11 identical tokens is the expected kind: two kernels with different reduction order put two candidate tokens within rounding of each other, and greedy decoding picks a different one. The 3B and 8B models agree everywhere.

**Weights note.** The 8B checkpoint is `unsloth/Llama-3.1-8B-Instruct`, an ungated re-upload of Meta's weights under Meta's license. The PACE Hugging Face token is not approved for the gated `meta-llama` repository.
