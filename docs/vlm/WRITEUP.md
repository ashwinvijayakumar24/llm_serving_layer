# Serving a vision-language model: what an image costs, and what caching it saves

This is the write-up of the third stage of this project. The first two stages
built a serving system for text-only Llama models
([single GPU](../SINGLE_GPU_RESULTS.md), [multi-GPU, fleet and agents](../WRITEUP.md)).
This stage adds images. The server now runs SmolVLM2-2.2B-Instruct, a small
vision-language model (a language model that also accepts pictures), with the
image encoder as a separate stage in front of the language model.

The work asked five questions and compared the answers with predictions that
were committed before any GPU job ran ([PREDICTIONS.md](PREDICTIONS.md)).

1. What does one image cost, stage by stage?
2. What do image requests do to text requests that share the GPU?
3. How should the encoder and the language model share one GPU?
4. What does caching an encoded image save, and how does that compare with
   the prefix cache that the server already had?
5. How does the result compare with vLLM?

Numbers below come from [results/vlm/SUMMARY.md](../../results/vlm/SUMMARY.md)
unless a finding is cited next to them. A script builds that file from the raw
result files, and each of its rows names the file, the Slurm job and the
commit. The running log of everything that happened, including mistakes, is
[FINDINGS.md](FINDINGS.md). Its entries are cited as V-001, V-002 and so on,
and each names the result files it rests on.

---

## Read this first: what the numbers are and are not

* **Hardware.** One NVIDIA L40S (48 GB) on Georgia Tech's PACE cluster, free
  `embers` queue, which can interrupt a job. The cost was $0. The plan named
  an A100 or H100; the L40S was the type that the queue actually granted, and
  every benchmark number here is from it.
* **Repeats.** Each point ran once. Small differences are not findings.
* **Request rates are coarse.** Load was offered at 1, 2, 4, 8, 12, 16, 24 and
  32 requests per second. "Sustains 8, fails at 12" means the limit is
  somewhere between the two.
* **Number format.** The server runs in 16-bit floats (fp16). Greedy output is
  not bit-stable in fp16 when two candidate tokens are nearly tied, so the
  correctness gates use a measured near-tie rule, described below.
* **One server change happened in the middle.** A memory defect found during
  the load experiments (section 3) was fixed before experiment E4 and the last
  six points of E2 ran. The first 17 points of E2 and all of E1, E3, E5 and E6
  ran on the server before the fix. None of those reached the condition that
  the fix changes, but they did have about 0.9 GiB more key-value cache.
* **Terms.** *Time to first token* is the delay from sending a request to
  receiving its first output token. *Prefill* is the language model's first
  pass over the whole prompt. The *KV cache* (key-value cache) is the
  per-token state the language model keeps so that it does not reread the
  prompt for every new token. A *tile* is one 384 by 384 pixel crop of the
  image; the encoder processes tiles, and each becomes 81 tokens.

---

## How the model takes an image

SmolVLM2 uses **embedding splicing**. The image encoder (SigLIP, 413 million
parameters) turns each tile into 81 vectors of the same width as the language
model's token embeddings. Those vectors are placed into the prompt at the
positions of placeholder tokens, and from there the language model treats them
like any other token. A photo of ordinary shape becomes 13 tiles, so 1,053
positions of a roughly 1,100-position prompt are image.

The other common design is **cross-attention**: the language model keeps the
image outside the prompt and looks at it through extra attention layers. That
keeps the prompt short, but it needs a model built for it. Splicing is why an
image is expensive here in a specific way: the image is paid for twice, once
in the encoder and again as 1,053 positions of prefill and KV memory.

The serving design that follows from this:

* **A separate encode stage.** A request with an image waits in an `ENCODING`
  state while the encoder runs, then joins the normal queue for the language
  model. Text requests skip the stage.
* **Content-derived ids.** The prefix cache (a cache of KV state for prompt
  prefixes that earlier requests already processed) finds matches by
  comparing token ids. Every image uses the same placeholder id, so two
  different photos would look identical to it. The server therefore replaces
  the placeholders with ids derived from a hash of the image bytes and the
  resize setting. Two requests share cached state only if they carry the same
  picture at the same size in the same place.
* **An image cache.** Encoder output is kept in a size-limited cache keyed by
  the same hash, so a repeated image skips preprocessing and encoding.
* **Lazy mode** (off by default). If the prefix cache already holds the KV
  state for an image and for at least one full block after it, the server
  skips the encoder for that request entirely.

### Is it correct?

Three gates had to pass before any measurement, and again after every change
to the server:

* **G1** compares our encoder's output with Hugging Face's on identical pixel
  tensors.
* **G2** compares full-model greedy output with a Hugging Face reference on 20
  image and question pairs.
* **G3** sends the same 30 requests through the HTTP server under nine
  configurations (batched, chunked prefill, forced preemption, caches on,
  lazy mode, tile cap) and requires the same tokens every time.

All three pass (V-017, V-020, V-028, V-038). Two things were not as planned:

* Hugging Face's own fp16 and fp32 outputs agree on only 9 of 20 pairs, where
  the prediction said at least 17 (V-014). Part of the cause is that the
  Hugging Face encoder computes slightly different position ids in half
  precision (V-011, V-017). "Identical to Hugging Face fp16" was a weaker
  standard than the plan assumed.
* fp16 output changes at near-ties when batch shape changes. The gates
  therefore accept a difference only where the measured gap between the top
  two candidates is small, and count everything else as a failure (V-021,
  V-023). The strict count stays in each gate file.

---

## 1. What one image costs (E1)

**An image of default size takes time to first token from 18 ms to 148 ms, and
the encoder is the largest part.**

One request at a time, no caches, mean time per stage in milliseconds:

| Longest edge | Tiles | Prompt tokens | Preprocess | Encode | Prefill | Time to first token |
|---|---|---|---|---|---|---|
| text only | 0 | 112 | - | - | - | 17.6 |
| 384 px | 1 | 108 | 5.9 | 9.5 | 13.8 | 34.9 |
| 768 px | 5 | 442 | 10.7 | 26.5 | 15.5 | 60.1 |
| 1,152 px | 8.9 | 856 | 16.2 | 47.4 | 31.9 | 118.0 |
| 1,536 px (default) | 14.0 | 1,108 | 21.3 | 73.9 | 50.5 | 147.8 |
| 2 images | 27 | 2,190 | 40.4 | 156.0 | 88.2 | 311.3 |
| 4 images | 54 | 4,522 | 80.0 | 312.9 | 168.7 | 599.1 |

Preprocessing is the CPU work of decoding, resizing and cutting the picture
into tiles. Tile counts are averages because photos of different shape get 13
or 17 tiles at the default size.

**Tokens per image is a setting, not a property of the picture.** The
`longest_edge` setting decides how many tiles the picture is cut into before
the encoder sees it. Going from 1,536 to 384 pixels cuts the image from about
1,100 tokens to 81 and time to first token from 148 ms to 35 ms. What that
gives up is small detail. A probe asked the model to read back six random
characters drawn at several font sizes (20 pictures per cell):

| Longest edge | 12 px text | 16 px | 24 px | 48 px |
|---|---|---|---|---|
| 384 px (81 tokens) | 3 of 20 | 14 of 20 | 19 of 20 | 20 of 20 |
| 768 px | 4 of 20 | 16 of 20 | 19 of 20 | 20 of 20 |
| 1,152 px | 16 of 20 | 19 of 20 | 20 of 20 | 20 of 20 |
| 1,536 px | 12 of 20 | 19 of 20 | 20 of 20 | 19 of 20 |

Large text survives any setting. Small text needs about 850 tokens or more.

**Against the predictions:**

| Prediction | Result |
|---|---|
| Token counts match the tiling formula exactly | Held: 60 of 60 probe cases (V-014) |
| Encoder time grows in a straight line with tiles | Held: about 5.7 ms per tile from 1 to 54 tiles |
| Encoding takes 1.5 to 2.5 times as long as prefill | Just under: 1.46 times |
| CPU preprocessing is the largest or second-largest stage | **Wrong.** It is the smallest of the three (21 ms of 148) |
| Time to first token is 8 to 15 times a text request's | Held at the low end: 8.4 times |
| Small-text reading drops sharply at 81 tokens | Partly. It is already poor at 405 tokens; the drop is between 857 and 441 prompt tokens |

---

## 2. What images do to everyone else (E2)

**Image requests hurt text requests in two ways: they lower the rate the
server can sustain, and they make the text requests' token stream stutter well
before that limit.**

Requests arrived at random times at a fixed average rate. A share of them
carried a new image each. The table gives the highest rate that held steady
and the lowest rate at which the queue grew without bound.

| Share of requests with an image | Last rate that held | First rate that failed |
|---|---|---|
| 0% | 24 | 32 |
| 10% | 16 | 24 |
| 25% | 12 | 16 |
| 50% | 8 | 12 |
| 100% | 4 | 6 |

The second effect shows in the gap between consecutive tokens of text
requests. At 8 requests per second the 99th-percentile gap is 31 ms with no
images, 108 ms at 10% images and 123 ms at 25% images. The cause is that the
encoder and the language model take turns on one GPU. While the encoder
processes a 13-tile image (about 70 ms), every text request that is in the
middle of generating waits.

**Against the predictions:**

| Prediction | Result |
|---|---|
| At 25% images the text requests' 99th-percentile token gap at least doubles | Held, and more: it quadruples (31 to 123 ms at 8 requests per second) |
| The sustainable rate at 50% images is under one third of the text-only rate | Not settled. The limit is between 8 and 12 against 24 to 32 for text, so the ratio is between a quarter and a half |

Points at 1 and 2 requests per second fail the load generator's steady-state
check although every request completes quickly. With so few requests in flight
the check's trend test is too sensitive. Those points are labelled and kept
(V-030, V-034).

---

## 3. Two stages, one GPU (E3, and a defect the experiments found)

### Limiting encoder work per step

**A cap on tiles per step trades image latency for smoother text, with no
sharp best value.** The scheduler runs in steps: each step it may encode some
tiles, then it runs one language-model pass for the whole batch. The cap
limits tiles per step. At 25% images and 8 requests per second:

| Tile cap per step | Text token gap, 99th percentile | Image time to first token, median |
|---|---|---|
| none | 121 ms | 314 ms |
| 13 | 119 ms | 329 ms |
| 4 | 87 ms | 410 ms |
| 1 | 60 ms | 678 ms |

A cap of 13 changes nothing, because one photo is 13 tiles. A cap of 4 takes
28% off the text stutter for 31% more image latency. A cap of 1 halves the
stutter and doubles image latency. The prediction (lower caps help text and
hurt images, with a knee near 4) had the direction right. The curve bends
gradually, so "knee" overstates it. Even a cap of 1 leaves the gap at twice
the text-only 31 ms.

### The defect: the encoder outran the language model

**Under overload the first version of the server ran the GPU out of memory and
its engine stopped** (V-036). It happened at 12 requests per second when half
or all requests carried a new image.

The language model admits a request only when it has free KV blocks, so its
memory use is bounded. The encoder had no such limit. It encoded for every
queued request as soon as it arrived, and each encoded image (4.3 MB) stayed
on the GPU until its request reached the language model. With up to 1,024
requests queued that is about 4.4 GiB that start-up had never set aside.

The fix has two parts. The encoder stops starting new work while requests that
wait for the language model already hold 512 MiB of encoded images. Start-up
reserves that amount, plus room for one running batch, before it sizes the KV
cache. After the fix the same loads run to the end: the server queues, then
refuses requests with HTTP 429 once 1,024 are waiting, and stays up (V-038).
The gates and GPU tests pass on the fixed server.

The lesson is the general one for a staged pipeline on one device: every stage
needs a limit tied to the stage after it, or the fastest stage fills memory
with work that nothing downstream is ready to take. The 512 MiB value is a
guess that keeps about four batches of images ready. It was not tuned.

---

## 4. What caching saves (E4, E5)

The server has two caches that can help a repeated image.

| | Image cache | Prefix cache |
|---|---|---|
| Stores | Encoder output | KV state of a prompt prefix |
| Size of one photo | 4.3 MB | about 206 MB |
| A hit skips | Preprocessing and encoding | Prefill of the shared positions (and encoding, only in lazy mode) |
| A hit needs | The same picture at the same size | The same picture **and** identical prompt before it |

Sizes are computed from the model's dimensions, not measured: 1,053 positions
of 2,048 two-byte numbers for the image cache, and 24 layers of keys and
values per position for the prefix cache.

### The image cache (E4)

**A hit removes about two thirds of an image's time to first token, and a high
hit rate doubles the load the server can carry.** One request at a time, mean
time to first token is 162 ms for a first send and 56 ms for a repeat, 65%
less.

Under load, with every request carrying an image (median time to first token):

| Share of repeats | 4 requests/s | 8 requests/s | 12 requests/s |
|---|---|---|---|
| 0% | 425 ms | queue grows | requests shed |
| 50% | 281 ms | 882 ms | queue grows |
| 95% | 150 ms | 183 ms | 1.2 s, queue growing slowly |

Even at 95% repeats the server does not hold 12 requests per second. A hit
skips the encoder but the language model still prefills about 1,100 positions
for every request.

**Against the predictions:**

| Prediction | Result |
|---|---|
| A hit removes 50 to 65% of image time to first token | Held at the top: 65% |
| At 95% hits the sustainable rate rises 1.5 to 2.5 times | Consistent, not pinned down: from between 4 and 6 to between 8 and 12 |
| 64 MB is enough for a popular set of 10 images | Held: same latency and same hit count as a 2 GiB cache |

The last result also marks a gap in the experiment. Ten images need 43 MB, so
the small cache was never too small, and E4 says nothing about a cache that
cannot hold its popular set.

### The prefix cache, and where the image sits in the prompt (E5)

**Where the image sits decides whether the prefix cache can reuse it.** A
prefix match runs from the first token until the first difference.

| Pattern | Positions reused | Prediction |
|---|---|---|
| Image first, then a new question | 1,072 of 1,107 | about 1,083 |
| Question first, image last | 0 | 0 |
| New image after a shared system prompt | 208 | 192 |
| Follow-up turns of a chat | 94.5 to 95.3% (V-031) | at least 95% |

Reuse happens in whole blocks of 16 positions, which accounts for 1,072 in
place of 1,083. The system prompt with its chat template was longer than the
estimate, so 13 blocks matched where 12 were expected. If the question comes
before the image, nothing about the image is reusable, because the differing
question text comes first.

**A prefix hit alone saves less than expected, because the encoder still
runs.** For "same image, new question" the repeat's prefill falls from 50 ms
to 14 ms, but preprocessing and encoding (about 90 ms) are unchanged, so time
to first token only falls from 145 ms to 111 ms. The server encodes before it
knows what the prefix cache holds.

Lazy mode is the fix for that, and it works for chats and almost never
otherwise:

| Pattern | Without lazy mode | With lazy mode | Requests that skipped the encoder |
|---|---|---|---|
| Chat, all turns (median) | 135.8 ms | 33.1 ms | 30 of 30 follow-ups |
| Same image, new question (repeats) | 111.2 ms | 112.9 ms | 1 of 20 |
| Popular images, new questions (repeats) | 141.0 ms | 140.9 ms | 5 of 717 |

Lazy mode needs the cached prefix to extend one full block past the end of the
image. A chat follow-up shares the whole first turn, so it always qualifies. A
new question differs a few tokens after the image, so it qualifies only when a
block boundary happens to fall in that gap. That explanation rests on the skip
counts; individual requests were not traced (V-033).

### Which cache saves more

**For repeated images with different questions, the image cache wins on both
counts.** On 1,000 requests over popular images (717 repeats), the median
repeat took 53 ms with the image cache and 141 ms with the prefix cache. The
image cache held all 283 distinct images in 1.25 GB. The prefix cache,
limited to 4 GiB, evicted constantly and reused 39.5% of prompt positions
(V-031).

The prediction said the prefix cache would save more per hit and the image
cache more in total. The second half held. The first half was wrong for this
server: a prefix hit saves about 35 ms of prefill, an image-cache hit saves
about 90 ms of preprocessing and encoding, and the image-cache entry is 48
times smaller. The prefix cache only comes out ahead per hit when lazy mode
applies, which in practice means chat follow-ups. There it removes both costs
and brings time to first token to 33 ms.

One number is unexplained. Prefix-cache repeats in the popular-images run took
136 ms even when they reused 1,072 positions, against 111 ms for the same
reuse in the small run, with identical stage times (V-040). Eviction work on
the request path is a candidate; it was not measured.

---

## 5. Against vLLM (E6)

**The image path costs about the same in both systems. vLLM generates tokens
about 2.4 times faster, and the gap widens under load.** Both ran in one job
on the same GPU, vLLM 0.31.0 with default settings.

One request at a time, median time to first token:

| Request | Ours | vLLM |
|---|---|---|
| Text only | 18.4 ms | 14.3 ms |
| Image, 384 px | 37.5 ms | 37.4 ms |
| Image, 768 px | 67.7 ms | 65.3 ms |
| Image, 1,152 px | 135.2 ms | 111.0 ms |
| Image, 1,536 px | 165.2 ms | 143.8 ms |

Both report the same prompt lengths, so both apply the size setting the same
way. Time per output token is 13 to 15 ms in ours and 5 to 6 ms in vLLM.

At 25% images and 8 requests per second:

| Measure (median) | Ours | vLLM |
|---|---|---|
| Time to first token, text requests | 95 ms | 22 ms |
| Time to first token, image requests | 323 ms | 151 ms |
| Time per output token | 37 ms | 7 ms |
| Whole request | 2,533 ms | 492 ms |

**Against the prediction** (image time to first token within 30% at low load;
vLLM ahead at saturation): the first half held, with a largest gap of 22%.
vLLM was not driven to saturation, so the second half is only supported by
its large lead at 8 requests per second.

Two causes of the gap are known and one is not. vLLM compiles its decode step
ahead of time; this server can do so for text models ([earlier
result](../../results/p05_cuda_graph/RESULTS.md)) but that path was left out
of scope here. The earlier comparison found per-step Python overhead in this
server. What is not explained is that this server's own text requests slow
down so much with a few requests in flight: 18 ms to first token alone, 80 ms
at 8 requests per second, and 13 ms per token rising to 28 ms (V-030, V-034).

---

## Six questions, answered briefly

1. **Embedding splicing or cross-attention?** Splicing puts image vectors in
   the prompt, so an image costs encoder time plus about 1,050 positions of
   prefill and KV memory. Cross-attention keeps the prompt short but needs a
   model with extra layers. SmolVLM2 splices.
2. **Why is tokens per image a design decision?** The resize setting picks the
   tile count. 81 tokens reads large text and costs 35 ms; 1,100 tokens reads
   small text and costs 148 ms.
3. **Why must a cache key identify image content?** Every image uses the same
   placeholder ids. A cache keyed on those would hand one user's picture
   state to another user's request. Keys here come from a hash of the bytes
   and the size setting.
4. **Encoder caching or KV prefix caching, which saves more?** For repeated
   images with new questions, the image cache: 90 ms saved against 35 ms, in
   one forty-eighth of the memory. For chat follow-ups, the prefix cache with
   lazy mode, which removes both the encoder and most of prefill.
5. **How do two stages contend for one GPU?** In time: an encode pass stalls
   every request that is generating, which quadruples the worst token gaps at
   25% images. In memory: an unbounded first stage filled the GPU until the
   engine died.
6. **Why does image position decide cache reuse?** A prefix match stops at the
   first difference. Image first: 1,072 of 1,107 positions reused. Question
   first: none.

---

## Limits

* One GPU type, one run per point, a queue that can interrupt jobs.
* The rate grid is coarse, so sustainable rates are ranges.
* E2 mixes two server versions and two image lists (1,000 and 5,000 COCO
  photos, both random samples). E4 ran entirely after the memory fix.
* The 512 MiB encode-ahead limit was not tuned, and its effect on throughput
  below overload was not measured separately.
* E4 never tested an image cache smaller than its popular set.
* vLLM was not driven to saturation.
* Three effects are observed and not explained: this server's slowdown with a
  few requests in flight, the missing lazy skips for individual requests, and
  the slower prefix repeats in the popular-images run.
* Images are COCO val2017 photos, which are almost all the same size. The
  resolution results come from changing the resize setting, not from varied
  source images.

## Reproducing

[RUNBOOK.md](RUNBOOK.md) lists every step and command. After the experiments,
`python3 scripts/vlm/summarize.py` rebuilds the summary tables.
