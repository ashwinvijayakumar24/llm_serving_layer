"""
On-device token sampling (Phase 0.6).

One call per step, one host transfer per step (`.tolist()` on the chosen ids),
whatever mix of greedy and sampled requests the batch holds.

GREEDY IS EXACTLY ARGMAX
------------------------
A batch with no sampled request takes the `torch.argmax` path the scheduler
used before this module existed, so every bit-identity gate in the project
(batch invariance, preemption equality, backend differential, TP vs TP=1) is
unaffected. Mixed batches compute argmax for their greedy rows too.

SAMPLING: THE EXPONENTIAL RACE
------------------------------
Drawing i ~ p is the same as taking argmax_i p_i / E_i with E_i ~ Exp(1)
independent. That turns sampling into one argmax over the batch, and — the
reason to prefer it over `torch.multinomial` — the noise for each ROW can come
from its own generator. So:

  * a request WITH a seed draws noise from a generator seeded by
    (seed, index of the token being generated). Its output is reproducible no
    matter which batch it shares, which step it lands on, or whether it was
    preempted and recomputed in between — the property vLLM's per-request
    seeds are for.
  * a request without a seed draws from one shared device generator.

Filters run in fp32 in this order: temperature, top-k, top-p (nucleus over the
temperature-scaled distribution), the same order vLLM and HF apply them.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = ["SamplingParams", "GREEDY", "sample"]


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    seed: int | None = None

    def __post_init__(self):
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")

    @property
    def is_greedy(self) -> bool:
        # top_k == 1 is greedy by definition, at any temperature.
        return self.temperature == 0.0 or self.top_k == 1


GREEDY = SamplingParams()

_MASK64 = (1 << 63) - 1


def _row_seed(seed: int, index: int) -> int:
    # splitmix64-style mix so (seed, index) pairs do not collide on simple sums.
    z = (seed * 0x9E3779B97F4A7C15 + index * 0xBF58476D1CE4E5B9 + 0x94D049BB133111EB) & _MASK64
    z ^= z >> 31
    return z & _MASK64


def _filter(logits: torch.Tensor, params: list[SamplingParams]) -> torch.Tensor:
    """Temperature, top-k, top-p on a (rows, vocab) fp32 tensor. Returns probabilities."""
    dev = logits.device
    temp = torch.tensor([p.temperature for p in params], device=dev, dtype=torch.float32)
    x = logits / temp.unsqueeze(1)

    ks = [p.top_k for p in params]
    if any(k > 0 for k in ks):
        vocab = x.shape[1]
        k_t = torch.tensor([k if k > 0 else vocab for k in ks], device=dev)
        kth = torch.sort(x, dim=1, descending=True).values.gather(1, (k_t - 1).unsqueeze(1))
        x = x.masked_fill(x < kth, float("-inf"))

    probs = torch.softmax(x, dim=1)

    ps = [p.top_p for p in params]
    if any(p < 1.0 for p in ps):
        p_t = torch.tensor(ps, device=dev, dtype=torch.float32).unsqueeze(1)
        sorted_p, idx = torch.sort(probs, dim=1, descending=True)
        # Keep a token if the mass strictly BEFORE it is < top_p: always keeps
        # the most likely token, and keeps exactly the smallest nucleus.
        before = torch.cumsum(sorted_p, dim=1) - sorted_p
        keep_sorted = before < p_t
        keep = torch.zeros_like(keep_sorted).scatter(1, idx, keep_sorted)
        probs = probs * keep
        probs = probs / probs.sum(dim=1, keepdim=True)
    return probs


def sample(
    logits: torch.Tensor,
    params: list[SamplingParams] | None,
    token_index: list[int] | None = None,
    generator: torch.Generator | None = None,
) -> list[int]:
    """
    logits: (rows, vocab) on device. params: one per row (None = all greedy).
    token_index: per row, how many tokens the request has already produced —
    the second half of a seeded row's noise key.
    """
    if params is None or all(p.is_greedy for p in params):
        return [int(t) for t in torch.argmax(logits, dim=-1).tolist()]

    rows = [i for i, p in enumerate(params) if not p.is_greedy]
    out = torch.argmax(logits, dim=-1)
    sub = logits[rows].float()
    probs = _filter(sub, [params[i] for i in rows])

    noise = torch.empty_like(probs)
    for j, i in enumerate(rows):
        p = params[i]
        if p.seed is not None:
            g = torch.Generator(device=logits.device)
            g.manual_seed(_row_seed(p.seed, (token_index or [0] * len(params))[i]))
            noise[j].exponential_(generator=g)
        else:
            noise[j].exponential_(generator=generator)
    chosen = torch.argmax(probs / noise, dim=1)
    out[rows] = chosen.to(out.dtype)
    return [int(t) for t in out.tolist()]
