"""scripts/fit_mock.py: the fit recovers a known line and reports the gap."""

from __future__ import annotations

import pytest

from scripts.fit_mock import compare, fit, linfit


def _rows(a, b, tpot):
    return {"rows": [{"prompt_tokens": L, "ttft_ms": a + b * L, "tpot_ms": tpot}
                     for L in (100, 1000, 4000, 7000) for _ in range(2)]}


def test_linfit_recovers_a_known_line():
    a, b, r2 = linfit([1, 2, 3, 4], [5, 7, 9, 11])
    assert (a, b, r2) == pytest.approx((3, 2, 1))
    with pytest.raises(ValueError):
        linfit([2, 2], [1, 3])


def test_fit_and_compare():
    real, mock = _rows(10, 0.05, 4.0), _rows(3, 0.02, 3.5)
    f = fit(real)
    assert f["prefill_ms_per_token"] == pytest.approx(0.05)
    assert f["env"]["MOCK_PREFILL_MS_PER_TOKEN"] == pytest.approx(0.05)
    c = compare(real, mock)
    at_7000 = c["ttft_by_length"][-1]
    assert at_7000["real_ttft_ms"] == pytest.approx(360)
    assert at_7000["mock_ttft_ms"] == pytest.approx(143)
    assert c["tpot_gap_pct"] == pytest.approx(-12.5)
