# vLLM and SGLang comparison, rerun with CUDA graphs

**Job:** 17215643, PACE `gpu-h200`, one H200, code `30d04d9`, 2026-12-15.
**Runs:** 4 systems × 7 load levels × 3 repeats = 84. All valid, no failed requests.

The original comparison ([`results/xengine`](../../docs/xengine/BENCHMARKS.md))
measured this server before it had CUDA-graph decode, which records a decode step
once and replays it without going back through Python. This rerun asks how much
that feature closes the gap in a full server, not just in an isolated step.

## Setup

- Llama 3.2 1B Instruct, fp16, greedy. 512 prompt tokens, 128 output tokens, every
  prompt unique.
- Closed loop: a fixed number of requests is always in flight. That number is the
  *concurrency*.
- All four systems ran one after another on the same GPU, with byte-identical
  requests: this server without graphs, this server with graphs, vLLM 0.31.0 and
  SGLang 0.5.21 (both at their defaults).

## Output tokens per second

Mean of 3 runs, with the lowest and highest run in brackets.

| Concurrency | Ours, no graphs | Ours, graphs | vLLM | SGLang |
|---|---|---|---|---|
| 1 | 115 (115–115) | **329** (319–347) | 714 (696–729) | 748 (742–753) |
| 2 | 225 (224–225) | **602** (583–637) | 1,340 (1,333–1,345) | 1,392 (1,386–1,397) |
| 4 | 428 (426–429) | **1,061** (1,034–1,113) | 2,524 (2,512–2,540) | 2,587 (2,577–2,599) |
| 8 | 749 (743–752) | **1,634** (1,602–1,680) | 4,270 (4,256–4,291) | 4,449 (4,436–4,464) |
| 16 | 1,366 (1,363–1,368) | **2,561** (2,512–2,642) | 7,283 (7,219–7,391) | 7,739 (7,662–7,796) |
| 32 | 2,148 (2,127–2,170) | **3,395** (3,323–3,452) | 10,773 (10,668–10,886) | 11,467 (11,135–11,714) |
| 64 | 2,326 (2,317–2,337) | **3,564** (3,513–3,609) | 12,582 (12,049–13,002) | 12,624 (12,355–12,783) |

## Latency

Median time per output token after the first, and median time to first token, in
milliseconds. Each is the mean of the three runs' medians.

| Concurrency | Per token: no graphs | graphs | vLLM | First token: no graphs | graphs | vLLM |
|---|---|---|---|---|---|---|
| 1 | 8.29 | 2.79 | 1.29 | 56 | 34 | 13 |
| 2 | 8.45 | 2.98 | 1.33 | 68 | 45 | 21 |
| 4 | 8.79 | 3.25 | 1.38 | 78 | 67 | 24 |
| 8 | 9.44 | 3.84 | 1.50 | 105 | 105 | 36 |
| 16 | 10.36 | 4.95 | 1.75 | 175 | 163 | 51 |
| 32 | 12.31 | 6.85 | 2.19 | 315 | 307 | 87 |
| 64 | 19.37 | 11.79 | 3.27 | 1,106 | 804 | 163 |

## Findings

1. **Graphs make the server 2.9× faster with one request at a time**, from 115 to
   329 tokens/s. Time per token falls from 8.29 to 2.79 ms, close to the 2.61 ms
   measured for the step alone
   ([p05](../p05_cuda_graph/RESULTS.md)). The gain carries over to a real server.
2. **The gain shrinks as load grows**, to 1.5× at 64. Larger batches spend more of
   each step computing on the GPU, so there is less waiting to remove.
3. **It is still slower than vLLM and SGLang.** At one request, graphs remove about
   79% of the per-token gap to vLLM (from 7.0 ms to 1.5 ms). Most of the time still
   lost per request is in decoding (about 190 ms), not in the first token (about 20 ms).
4. **Graphs do not fix the wait for the first token under load.** At 32 and 64
   requests, only 89% and 28% of ours met the latency target (434 ms to first token,
   27.8 ms per token), against 88% and 25% without graphs. vLLM and SGLang met it for
   every request. Every miss was a slow first token; no request missed the
   per-token target.

## What probably explains the rest

This job did not test these.

- **Scheduling overlap.** vLLM and SGLang prepare the next step while the GPU runs
  the current one. Turning that off cost each about 35% at one request in the
  original study. This server does not have it.
- **Batch limit.** This server runs at most 32 requests at once, so at 64 half of
  them are waiting.
- **Prefill.** Graphs cover decoding only. Processing prompts is unchanged.

## Is the comparison consistent with the original?

At one request, the three systems measured in October came within 2.1% of their
original speeds. vLLM and SGLang stayed within 2% at 16 and 64 as well. This server
without graphs ran 4.5% faster at 16 and 10.2% faster at 64 than in October. The
node and the code both changed, so the cause is unknown.

## Caveats

- The job ran on the free `embers` queue, so the harness stamps it "not
  publishable". It was not preempted.
- With graphs, the third repeat was faster than the first two at most load levels
  (347 against 319–320 tokens/s at one request). The cause is unknown, so treat
  differences under 10% as noise.
- One model, one prompt shape and one GPU type.

## Files

`W1/<system>/concurrency<n>_rep<r>.json` holds the raw samples for each run, next to
each server's log. `xengine_17215643.log` is the full job log.

Reproduce on PACE with `scripts/xengine/submit.sh graphs`.
