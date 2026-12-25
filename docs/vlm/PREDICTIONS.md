# Predictions, written before any measurement

Committed on 2026-12-25, before the first GPU job of the vision work. Each
experiment's result will be recorded next to its prediction in
`docs/vlm/FINDINGS.md`, including the ones that turn out wrong.

Estimates the predictions rest on, from operation counts only:

- The vision encoder (413 million parameters, 729 patches per tile) needs about
  0.6 trillion floating-point operations per tile, so 7.8 trillion for a
  13-tile photo.
- Prefill (the language model's first pass over the prompt) of that photo's
  1,097-position prompt needs about 3.5 trillion.
- Language-model KV memory is 24 layers x 2 x 2048 x 2 bytes = 0.19 MB per
  position, so about 206 MB for one photo prompt. The photo's cached encoder
  output is 1,053 x 2048 x 2 bytes = 4.3 MB.

| # | Question | Prediction |
|---|---|---|
| E1 | What does one image cost, by stage, as `longest_edge` and image count change? | Token counts match `tiles.py` exactly. Encoder time grows linearly with tiles. At default settings GPU encoding takes 1.5 to 2.5 times as long as prefill. CPU preprocessing is the largest or second-largest stage. Time to first token is 8 to 15 times that of a 50-token text request. Reading small text drops sharply at 81 tokens per image |
| E2 | How does a growing share of image requests (0, 10, 25, 50, 100%) affect all requests? | With no cap on encoder work per step, at 25% images the text requests' 99th-percentile gap between tokens at least doubles. The sustainable request rate at 50% images is under one third of the text-only rate |
| E3 | How should the encoder and the language model share one GPU? Tile cap per step: none, 13, 4, 1 | Lower caps bring the text token gap back toward the text-only baseline and raise image time to first token. The knee is near 4 tiles |
| E4 | What does the image cache buy as hit rate rises from 0 to 95%, with the prefix cache off? | A hit removes preprocessing and encoding, 50 to 65% of image time to first token. At 95% hits saturated throughput rises 1.5 to 2.5 times. A 64 MB budget is enough for a 10-image popular set |
| E5 | When does the prefix cache reuse an image's KV? | Follow-up chat turns reuse at least 95% of earlier positions. Image first, new question: about 1,083 of 1,097 positions reused. Question first, image last: no image positions reused. New image after a shared 200-token system prompt: exactly 192 positions reused. Under a 4 GB budget and 1,000 images, the prefix cache saves more per hit and the image cache saves more in total |
| E6 | How does vLLM 0.31.0 compare? | Image time to first token within 30% of ours at low load. vLLM ahead at saturation |

M0 has two predictions of its own:

- fp16 and fp32 Hugging Face outputs are identical on at least 17 of the 20
  gate pairs, and every divergence starts at a step where the fp32 top-two
  logit margin is under 0.05.
- vLLM reports the same prompt length as the Hugging Face processor for every
  smoke-test request.
