"""Exact binomial computations.

All probabilities are computed from the full probability mass function in
log space, which is exact up to floating point rounding for any ``n`` that
fits in memory and avoids the cancellation of ``1 - cdf`` in the tails.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "binomial_pmf",
    "binomial_sf",
    "clopper_pearson",
    "clopper_pearson_lower",
    "clopper_pearson_upper",
    "critical_value",
]


@lru_cache(maxsize=4096)
def _log_binomial_coefficients(n: int) -> NDArray[np.float64]:
    k = np.arange(1, n + 1, dtype=np.float64)
    steps = np.log((n - k + 1.0) / k)
    return np.concatenate(([0.0], np.cumsum(steps)))


def binomial_pmf(n: int, p: float) -> NDArray[np.float64]:
    """Return ``P(X = k)`` for ``k = 0, ..., n`` and ``X ~ Binomial(n, p)``."""
    if p <= 0.0:
        out = np.zeros(n + 1)
        out[0] = 1.0
        return out
    if p >= 1.0:
        out = np.zeros(n + 1)
        out[n] = 1.0
        return out
    k = np.arange(n + 1, dtype=np.float64)
    log_pmf = _log_binomial_coefficients(n) + k * math.log(p) + (n - k) * math.log1p(-p)
    pmf: NDArray[np.float64] = np.exp(log_pmf - log_pmf.max())
    pmf /= pmf.sum()
    return pmf


def binomial_sf(k: int, n: int, p: float) -> float:
    """Return the upper tail ``P(X >= k)`` for ``X ~ Binomial(n, p)``.

    Examples
    --------
    >>> round(binomial_sf(9, 10, 0.5), 6)
    0.010742
    """
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return float(min(1.0, binomial_pmf(n, p)[k:].sum()))


def clopper_pearson_lower(x: int, n: int, alpha: float) -> float:
    """One-sided exact lower confidence bound at level ``1 - alpha``.

    It is the smallest ``p`` with ``P(X >= x | p) >= alpha``, so a true
    proportion below the bound would make the observed count, or a larger
    one, a rare event.

    Examples
    --------
    >>> round(clopper_pearson_lower(20, 20, 0.05), 4)
    0.8609
    """
    if x <= 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if binomial_sf(x, n, mid) < alpha:
            lo = mid
        else:
            hi = mid
    return lo


def clopper_pearson_upper(x: int, n: int, alpha: float) -> float:
    """One-sided exact upper confidence bound at level ``1 - alpha``."""
    if x >= n:
        return 1.0
    return 1.0 - clopper_pearson_lower(n - x, n, alpha)


def clopper_pearson(x: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Two-sided exact Clopper-Pearson interval at level ``1 - alpha``.

    Examples
    --------
    >>> lo, hi = clopper_pearson(0, 20)
    >>> lo, round(hi, 4)
    (0.0, 0.1684)
    """
    return clopper_pearson_lower(x, n, alpha / 2.0), clopper_pearson_upper(x, n, alpha / 2.0)


def critical_value(n: int, target: float, alpha: float) -> int:
    """Smallest count ``c`` with ``P(X >= c | target) <= alpha``.

    An exact one-sided test of ``H0: p <= target`` rejects when at least
    ``c`` of ``n`` trials succeed. Returns ``n + 1`` when even ``n`` successes
    are not enough.

    Examples
    --------
    >>> critical_value(29, 0.9, 0.05)
    29
    >>> critical_value(28, 0.9, 0.05)
    29
    """
    pmf = binomial_pmf(n, target)
    tail = np.cumsum(pmf[::-1])[::-1]
    idx = np.nonzero(tail <= alpha)[0]
    return int(idx[0]) if idx.size else n + 1
