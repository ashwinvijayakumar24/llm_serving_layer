# Correction: synthetic prompt "tokens" are words, about 3 tokens each

Found 2026-12-14 while reading the P/D failure (job 17123536).

## What is wrong

`bench/loadgen.py` builds synthetic prompts from words like `w12345` and
draws their count from `prompt_mean_tokens` (and from `--prompt-tokens` in
`bench/run_p2.py`). The count is the number of **words**, not tokens.
Tokenized with the Llama-3.1 chat template, each word is about 3 tokens:

| Words requested | Real tokens | Tokens per word |
|---|---|---|
| 128 | 424 | 3.31 |
| 512 | 1,576 | 3.08 |
| 2,048 | 6,184 | 3.02 |
| 4,800 | 14,440 | 3.01 |
| 8,192 | 24,616 | 3.00 |

Prompt lengths are also lognormal with sigma 0.8 (mean = the requested
value) and capped at 8,192 words. So with a requested mean of 2,048, about
1 request in 5 was over the server's 8,192-token cap and got HTTP 413.

## Which results this affects

Every benchmark that uses `bench.loadgen` synthetic prompts. Their numbers
are real measurements, but the prompt sizes in their labels are about 3×
too small:

| Benchmark | Labeled prompt | Real mean prompt |
|---|---|---|
| `p2_bench` (Phase 2 curves) | 128 tokens | ~420 tokens |
| `graph_serving_bench` (Phase 0.5 served, tp=1 and tp=2) | 512 tokens | ~1,580 tokens |
| `tp_bench` default | 512 tokens | ~1,580 tokens |
| `tp_bench` L40S run 17081960 | 512 tokens | ~1,580 tokens |
| `pd_bench` before `--prompt-unit token` | 2,048 tokens | ~6,200 tokens, with ~20% rejected (413) |
| `run_p3` and drivers built on it | `length` tokens | ~3 × `length` |

The prefix-sharing workloads in `bench/workloads/` build their own text and
were not checked here.

## What changed

- `LoadGenConfig.prompt_unit` / `run_p2 --prompt-unit`: `"word"` (the
  default, so old runs stay reproducible) or `"token"` (converted at 3.0
  tokens per word, capped at `prompt_cap_tokens`, 8,000 by default).
- `pd_bench.sbatch` uses `--prompt-unit token`. Its results are new, so
  nothing earlier needs to stay comparable.
- The router no longer quarantines a replica on a client error (4xx other
  than 429). Before, each 413 took a healthy replica out of rotation.

Resume or write-up numbers quoted with a prompt size should use the real
size from this table.
