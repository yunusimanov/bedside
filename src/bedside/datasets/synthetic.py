"""Synthetic validation cohorts with known properties.

Scores follow the binormal model: negatives are standard normal and
positives normal with mean ``sqrt(2) * Phi^-1(auc)``, which gives exactly the
requested area under the ROC curve. Because the score distributions are
known, the true sensitivity and specificity at any threshold are known too,
which is what the coverage tests and benchmarks use.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from numpy.typing import NDArray

from bedside._utils.validation import check_count, check_probability
from bedside.exceptions import ValidationError

__all__ = ["Cohort", "binormal_separation", "simulate_cohort", "simulate_scores", "true_rates"]

_NORMAL = NormalDist()


def binormal_separation(auc: float) -> float:
    """Mean of the positive scores that gives the requested AUC.

    Examples
    --------
    >>> round(binormal_separation(0.5), 6), round(binormal_separation(0.9), 4)
    (0.0, 1.8124)
    """
    auc = check_probability(auc, "auc")
    if auc < 0.5:
        raise ValidationError("auc must be at least 0.5")
    return math.sqrt(2.0) * _NORMAL.inv_cdf(auc)


def true_rates(threshold: float, auc: float) -> tuple[float, float]:
    """Return the true sensitivity and specificity of the binormal model at a threshold.

    Examples
    --------
    >>> [round(v, 4) for v in true_rates(0.0, 0.9)]
    [0.965, 0.5]
    """
    mu = binormal_separation(auc)
    return 1.0 - _NORMAL.cdf(threshold - mu), _NORMAL.cdf(threshold)


def simulate_scores(
    n: int, *, prevalence: float = 0.2, auc: float = 0.85, seed: int | None = None
) -> tuple[NDArray[np.int_], NDArray[np.float64]]:
    """Simulate reference labels and binormal scores.

    Returns
    -------
    y_true, scores : ndarray
        Labels with exactly ``round(n * prevalence)`` positives, and scores.
    """
    n = check_count(n, "n", 1)
    prevalence = check_probability(prevalence, "prevalence")
    rng = np.random.default_rng(seed)
    n_pos = round(n * prevalence)
    y = np.zeros(n, dtype=int)
    y[:n_pos] = 1
    rng.shuffle(y)
    scores = rng.standard_normal(n) + binormal_separation(auc) * y
    return y, scores


@dataclass(frozen=True)
class Cohort:
    """A simulated validation cohort.

    Attributes
    ----------
    y_true : ndarray
        Reference standard.
    scores : ndarray
        Model scores.
    age : ndarray
        Age in years, uniform on 18 to 95.
    sex : ndarray
        ``"F"`` or ``"M"``.
    site : ndarray
        ``"A"``, ``"B"`` or ``"C"``.
    auc_by_age : dict
        True AUC in each age band used by the simulation.
    """

    y_true: NDArray[np.int_]
    scores: NDArray[np.float64]
    age: NDArray[np.float64]
    sex: NDArray[np.object_]
    site: NDArray[np.object_]
    auc_by_age: dict[str, float]


def simulate_cohort(
    n: int,
    *,
    prevalence: float = 0.2,
    auc: float = 0.9,
    elderly_auc: float = 0.8,
    seed: int | None = None,
) -> Cohort:
    """Simulate a cohort in which the model is weaker in patients aged 80+.

    Performance that degrades in a subgroup is the typical reason why an
    overall validation can pass while a subgroup fails, so this generator is
    used throughout the documentation.

    Examples
    --------
    >>> cohort = simulate_cohort(1000, seed=0)
    >>> cohort.y_true.shape, sorted(set(cohort.site))
    ((1000,), ['A', 'B', 'C'])
    """
    n = check_count(n, "n", 1)
    prevalence = check_probability(prevalence, "prevalence")
    rng = np.random.default_rng(seed)
    age = rng.uniform(18.0, 95.0, n)
    y = (rng.random(n) < prevalence).astype(int)
    separation = np.where(age >= 80, binormal_separation(elderly_auc), binormal_separation(auc))
    scores = rng.standard_normal(n) + separation * y
    sex = rng.choice(np.array(["F", "M"], dtype=object), n)
    site = rng.choice(np.array(["A", "B", "C"], dtype=object), n)
    return Cohort(
        y_true=y,
        scores=scores,
        age=age,
        sex=sex,
        site=site,
        auc_by_age={"<80": auc, "80+": elderly_auc},
    )
