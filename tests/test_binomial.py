from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from bedside._utils.binomial import (
    binomial_pmf,
    binomial_sf,
    clopper_pearson,
    clopper_pearson_lower,
    clopper_pearson_upper,
    critical_value,
)


@pytest.mark.parametrize("n", [1, 7, 50, 400, 3000])
@pytest.mark.parametrize("p", [0.0, 0.001, 0.3, 0.9, 0.999, 1.0])
def test_pmf_matches_scipy(n, p):
    np.testing.assert_allclose(
        binomial_pmf(n, p), stats.binom.pmf(np.arange(n + 1), n, p), atol=1e-12
    )


def test_sf_and_bounds_match_scipy(rng):
    for _ in range(300):
        n = int(rng.integers(1, 500))
        x = int(rng.integers(0, n + 1))
        alpha = float(rng.choice([0.01, 0.05, 0.1]))
        k = int(rng.integers(-1, n + 3))
        p = float(rng.random())
        assert binomial_sf(k, n, p) == pytest.approx(stats.binom.sf(k - 1, n, p), abs=1e-11)
        lo, hi = clopper_pearson(x, n, alpha)
        exp_lo = 0.0 if x == 0 else stats.beta.ppf(alpha / 2, x, n - x + 1)
        exp_hi = 1.0 if x == n else stats.beta.ppf(1 - alpha / 2, x + 1, n - x)
        assert lo == pytest.approx(exp_lo, abs=1e-9)
        assert hi == pytest.approx(exp_hi, abs=1e-9)
        one_lo = 0.0 if x == 0 else stats.beta.ppf(alpha, x, n - x + 1)
        assert clopper_pearson_lower(x, n, alpha) == pytest.approx(one_lo, abs=1e-9)
        one_hi = 1.0 if x == n else stats.beta.ppf(1 - alpha, x + 1, n - x)
        assert clopper_pearson_upper(x, n, alpha) == pytest.approx(one_hi, abs=1e-9)


def test_critical_value_definition(rng):
    for _ in range(200):
        n = int(rng.integers(1, 300))
        target = float(rng.uniform(0.5, 0.99))
        alpha = float(rng.choice([0.01, 0.05]))
        c = critical_value(n, target, alpha)
        if c <= n:
            assert stats.binom.sf(c - 1, n, target) <= alpha
        if c >= 1:
            assert stats.binom.sf(c - 2, n, target) > alpha
