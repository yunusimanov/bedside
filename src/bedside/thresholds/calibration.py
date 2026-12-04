r"""Finite-sample threshold calibration with guaranteed sensitivity or specificity.

A model that outputs a risk score becomes a test only once a threshold is
chosen. The usual practice, picking the threshold at which the *observed*
sensitivity on local data equals the target, misses the target about half of
the time on new patients. bedside instead chooses the threshold from order
statistics so that

.. math::

    P\big(\text{true sensitivity at the threshold} \ge \tau\big) \ge 1 - \alpha,

where the probability is over the calibration sample. The guarantee is exact
for every sample size, needs no distributional assumption on the scores, and
remains valid (conservative) with tied scores. It is the Neyman-Pearson
umbrella construction of Tong, Feng and Li (2018) applied to each class.

Sensitivity
    Let ``s(1) <= ... <= s(n)`` be the scores of the ``n`` positive
    calibration cases and use the threshold ``t = s(k)`` (positive when
    ``score >= t``). The true miss rate ``F(t-)`` is stochastically
    smaller than the ``k``-th uniform order statistic, so the guarantee fails
    with probability at most ``P(Binomial(n, 1 - tau) <= k - 1)``. bedside
    uses the largest ``k`` for which this is at most ``alpha``.

Specificity
    With negative scores ``v(1) <= ... <= v(m)``, a threshold just above
    ``v(j)`` has true specificity ``F(v(j))``, which is stochastically larger
    than the ``j``-th uniform order statistic. The guarantee fails with
    probability at most ``P(Binomial(m, tau) >= j)``, and bedside uses the
    smallest ``j`` that makes this at most ``alpha``.

Every threshold below the sensitivity limit keeps the sensitivity guarantee
and every threshold above the specificity limit keeps the specificity
guarantee, so with both requirements any threshold in between works
(each limit at ``alpha / 2``, by the union bound).
"""

from __future__ import annotations

import contextlib
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from bedside._utils.binomial import binomial_pmf, binomial_sf, critical_value
from bedside._utils.validation import (
    as_binary,
    as_groups,
    as_scores,
    check_alpha,
    check_probability,
    check_same_length,
)
from bedside.exceptions import InfeasibleError, ValidationError
from bedside.validation.acceptance import minimum_trials
from bedside.validation.confusion import ConfusionCounts

__all__ = [
    "GroupThresholds",
    "Guarantee",
    "ThresholdCalibration",
    "calibrate_threshold",
    "calibrate_threshold_by_group",
]

Optimize = Literal["sensitivity", "specificity"]


@dataclass(frozen=True)
class Guarantee:
    """A finite-sample guarantee attached to a threshold.

    Attributes
    ----------
    metric : {"sensitivity", "specificity"}
        The guaranteed measure.
    target : float
        Guaranteed minimum value.
    alpha : float
        The guarantee holds with probability at least ``1 - alpha`` over the
        calibration sample.
    n : int
        Calibration cases of the relevant class.
    rank : int
        Order statistic (1-based, ascending) that defines the limit.
    limit : float
        The most extreme threshold that keeps the guarantee: thresholds at
        or below it (sensitivity) or at or above it (specificity) qualify.
    violation_bound : float
        Exact upper bound on the probability that the guarantee fails; at
        most ``alpha``.
    """

    metric: str
    target: float
    alpha: float
    n: int
    rank: int
    limit: float
    violation_bound: float


def _sensitivity_limit(positive: NDArray[np.float64], target: float, alpha: float) -> Guarantee:
    n = positive.size
    if n == 0 or target**n > alpha:
        raise InfeasibleError(
            f"guaranteeing sensitivity {target:g} with confidence {1 - alpha:g} needs at least "
            f"{minimum_trials(target, alpha)} positive calibration cases, got {n}"
        )
    cdf = np.cumsum(binomial_pmf(n, 1.0 - target))  # cdf[k - 1] = P(Bin <= k - 1)
    k = int(np.nonzero(cdf <= alpha)[0][-1]) + 1
    ordered = np.sort(positive)
    return Guarantee(
        metric="sensitivity",
        target=target,
        alpha=alpha,
        n=n,
        rank=k,
        limit=float(ordered[k - 1]),
        violation_bound=float(min(1.0, cdf[k - 1])),
    )


def _specificity_limit(negative: NDArray[np.float64], target: float, alpha: float) -> Guarantee:
    m = negative.size
    j = critical_value(m, target, alpha) if m else 1
    if m == 0 or j > m:
        raise InfeasibleError(
            f"guaranteeing specificity {target:g} with confidence {1 - alpha:g} needs at least "
            f"{minimum_trials(target, alpha)} negative calibration cases, got {m}"
        )
    ordered = np.sort(negative)
    return Guarantee(
        metric="specificity",
        target=target,
        alpha=alpha,
        n=m,
        rank=j,
        limit=float(np.nextafter(ordered[j - 1], np.inf)),
        violation_bound=binomial_sf(j, m, target),
    )


def _naive_threshold(
    positive: NDArray[np.float64],
    negative: NDArray[np.float64],
    sensitivity: float | None,
    specificity: float | None,
) -> float | None:
    """Threshold that just meets the targets on the calibration data itself."""
    upper = np.inf
    lower = -np.inf
    if sensitivity is not None and positive.size:
        ordered = np.sort(positive)
        k = int(np.floor(positive.size * (1.0 - sensitivity) + 1e-12)) + 1
        upper = float(ordered[min(k, positive.size) - 1])
    if specificity is not None and negative.size:
        ordered = np.sort(negative)
        j = int(np.ceil(negative.size * specificity - 1e-12))
        lower = float(np.nextafter(ordered[max(j, 1) - 1], np.inf))
    if lower > upper:
        return None
    if sensitivity is not None:
        return upper
    return lower


@dataclass(frozen=True)
class ThresholdCalibration:
    """A score threshold with finite-sample performance guarantees.

    A case is positive when its score is at or above :attr:`threshold`.

    Attributes
    ----------
    threshold : float
        The calibrated threshold.
    guarantees : dict of str to Guarantee
        One guarantee per requirement. All hold simultaneously with
        probability at least ``1 - alpha``.
    alpha : float
        Overall error probability of the guarantees.
    calibration : ConfusionCounts
        The 2 x 2 table on the calibration data at :attr:`threshold`.
    naive_threshold : float or None
        The threshold that just meets the targets on the calibration data,
        without a guarantee, for comparison.
    """

    threshold: float
    guarantees: dict[str, Guarantee]
    alpha: float
    calibration: ConfusionCounts
    naive_threshold: float | None

    def predict(self, scores: ArrayLike) -> NDArray[np.int_]:
        """Return 1 for scores at or above the threshold and 0 otherwise."""
        return (as_scores(scores) >= self.threshold).astype(int)

    def evaluate(self, y_true: ArrayLike, scores: ArrayLike) -> ConfusionCounts:
        """Return the 2 x 2 table of the thresholded scores on other data."""
        return ConfusionCounts.from_scores(y_true, scores, self.threshold)

    def summary(self) -> str:
        """Return a multi-line description."""
        lines = [f"threshold: score >= {self.threshold:.6g} is positive"]
        for g in self.guarantees.values():
            lines.append(
                f"guaranteed {g.metric} >= {g.target:g} with probability >= "
                f"{1 - g.alpha:g} (order statistic {g.rank} of {g.n}; "
                f"failure probability <= {g.violation_bound:.4f})"
            )
        c = self.calibration
        lines.append(
            "on the calibration data: "
            f"sensitivity {c.proportion('sensitivity'):.3f}, "
            f"specificity {c.proportion('specificity'):.3f}"
        )
        if self.naive_threshold is not None:
            lines.append(
                f"naive threshold matching the targets on the same data: "
                f"{self.naive_threshold:.6g} (no guarantee)"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary."""
        return {
            "threshold": self.threshold,
            "alpha": self.alpha,
            "naive_threshold": self.naive_threshold,
            "calibration_counts": self.calibration.to_dict(),
            "guarantees": {
                m: {
                    "target": g.target,
                    "alpha": g.alpha,
                    "n": g.n,
                    "rank": g.rank,
                    "limit": g.limit,
                    "violation_bound": g.violation_bound,
                }
                for m, g in self.guarantees.items()
            },
        }


def _check_targets(
    sensitivity: float | None, specificity: float | None
) -> tuple[float | None, float | None]:
    if sensitivity is None and specificity is None:
        raise ValidationError("give a sensitivity target, a specificity target, or both")
    sens = None if sensitivity is None else check_probability(sensitivity, "sensitivity")
    spec = None if specificity is None else check_probability(specificity, "specificity")
    return sens, spec


def _limits(
    positive: NDArray[np.float64],
    negative: NDArray[np.float64],
    sensitivity: float | None,
    specificity: float | None,
    alpha: float,
) -> dict[str, Guarantee]:
    k = (sensitivity is not None) + (specificity is not None)
    each = alpha / k
    out = {}
    if sensitivity is not None:
        out["sensitivity"] = _sensitivity_limit(positive, sensitivity, each)
    if specificity is not None:
        out["specificity"] = _specificity_limit(negative, specificity, each)
    return out


def _choose(guarantees: dict[str, Guarantee], optimize: Optimize | None) -> float:
    upper = guarantees["sensitivity"].limit if "sensitivity" in guarantees else np.inf
    lower = guarantees["specificity"].limit if "specificity" in guarantees else -np.inf
    if lower > upper:
        raise InfeasibleError(
            "no threshold guarantees both targets: the specificity limit "
            f"{lower:.6g} lies above the sensitivity limit {upper:.6g}; the model "
            "may not reach both targets, or more calibration data is needed"
        )
    if optimize is None:
        optimize = "specificity" if "sensitivity" in guarantees else "sensitivity"
    if optimize not in ("sensitivity", "specificity"):
        raise ValidationError(f"optimize must be 'sensitivity' or 'specificity', got {optimize!r}")
    if optimize == "specificity":
        return float(upper) if np.isfinite(upper) else float(lower)
    return float(lower) if np.isfinite(lower) else float(upper)


def calibrate_threshold(
    y_true: ArrayLike,
    scores: ArrayLike,
    *,
    sensitivity: float | None = None,
    specificity: float | None = None,
    alpha: float = 0.05,
    optimize: Optimize | None = None,
) -> ThresholdCalibration:
    """Choose a score threshold with guaranteed sensitivity and/or specificity.

    Parameters
    ----------
    y_true : array-like of {0, 1}
        Reference standard of the calibration cases.
    scores : array-like of float
        Model scores; higher means more likely positive.
    sensitivity, specificity : float, optional
        Targets to guarantee. At least one is required.
    alpha : float
        The guarantees hold together with probability at least
        ``1 - alpha`` over the calibration sample. With two targets each
        limit uses ``alpha / 2``.
    optimize : {"sensitivity", "specificity"}, optional
        Which measure to make as large as possible among the qualifying
        thresholds. By default, a sensitivity target is met with the
        highest qualifying threshold (best specificity) and a specificity
        target alone with the lowest (best sensitivity).

    Returns
    -------
    ThresholdCalibration

    Raises
    ------
    InfeasibleError
        If there are too few cases of a class, or no threshold meets both
        targets.

    Examples
    --------
    >>> from bedside.datasets import simulate_scores
    >>> y, s = simulate_scores(2000, prevalence=0.25, auc=0.9, seed=1)
    >>> cal = calibrate_threshold(y, s, sensitivity=0.9)
    >>> g = cal.guarantees["sensitivity"]
    >>> g.n, g.rank, round(g.violation_bound, 4)
    (500, 39, 0.0393)
    >>> cal.threshold < cal.naive_threshold
    True
    """
    truth = as_binary(y_true, "y_true")
    s = as_scores(scores)
    check_same_length(y_true=truth, scores=s)
    alpha = check_alpha(alpha)
    sens, spec = _check_targets(sensitivity, specificity)
    positive, negative = s[truth == 1], s[truth == 0]
    guarantees = _limits(positive, negative, sens, spec, alpha)
    threshold = _choose(guarantees, optimize)
    return ThresholdCalibration(
        threshold=threshold,
        guarantees=guarantees,
        alpha=alpha,
        calibration=ConfusionCounts.from_scores(truth, s, threshold),
        naive_threshold=_naive_threshold(positive, negative, sens, spec),
    )


@dataclass(frozen=True)
class GroupThresholds:
    """Thresholds with guarantees in every subgroup.

    Attributes
    ----------
    threshold : float or None
        A common threshold whose guarantees hold in all subgroups at once
        with probability at least ``1 - alpha``, or ``None`` if there is
        none.
    per_group : dict
        A separate :class:`ThresholdCalibration` per subgroup, or ``None``
        when the subgroup alone cannot support the guarantee.
    alpha : float
        Overall error probability.
    alpha_per_group : float
        Error probability used within each subgroup (``alpha / G`` when
        ``simultaneous``).
    reason : str
        Why no common threshold exists, if so.
    """

    threshold: float | None
    per_group: dict[Hashable, ThresholdCalibration | None]
    alpha: float
    alpha_per_group: float
    reason: str = ""

    @property
    def infeasible_groups(self) -> list[Hashable]:
        """Subgroups too small, or too poorly separated, for the guarantee."""
        return [g for g, c in self.per_group.items() if c is None]

    def summary(self) -> str:
        """Return a multi-line description."""
        lines = []
        if self.threshold is None:
            lines.append(f"no common threshold: {self.reason}")
        else:
            lines.append(
                f"common threshold {self.threshold:.6g}: guarantees hold in all "
                f"{len(self.per_group)} subgroups together with probability >= {1 - self.alpha:g}"
            )
        for g, cal in self.per_group.items():
            if cal is None:
                lines.append(f"  {g}: infeasible at alpha={self.alpha_per_group:.4g}")
            else:
                limits = ", ".join(
                    f"{m} limit {q.limit:.6g} (n={q.n})" for m, q in cal.guarantees.items()
                )
                lines.append(f"  {g}: own threshold {cal.threshold:.6g}; {limits}")
        return "\n".join(lines)


def calibrate_threshold_by_group(
    y_true: ArrayLike,
    scores: ArrayLike,
    groups: ArrayLike | Sequence[Hashable],
    *,
    sensitivity: float | None = None,
    specificity: float | None = None,
    alpha: float = 0.05,
    simultaneous: bool = True,
    optimize: Optimize | None = None,
) -> GroupThresholds:
    """Calibrate one threshold that keeps its guarantees in every subgroup.

    Each subgroup gets its own sensitivity and specificity limits. A common
    threshold must lie below every sensitivity limit and above every
    specificity limit. With ``simultaneous=True`` each subgroup uses
    ``alpha / G`` so that all guarantees hold together with probability at
    least ``1 - alpha`` (Bonferroni).

    Examples
    --------
    >>> from bedside.datasets import simulate_cohort
    >>> from bedside.validation import age_bands
    >>> cohort = simulate_cohort(8000, prevalence=0.3, seed=2)
    >>> result = calibrate_threshold_by_group(
    ...     cohort.y_true, cohort.scores, age_bands(cohort.age), sensitivity=0.85
    ... )
    >>> result.threshold is not None, len(result.per_group)
    (True, 4)
    """
    truth = as_binary(y_true, "y_true")
    s = as_scores(scores)
    labels = as_groups(groups)
    check_same_length(y_true=truth, scores=s, groups=labels)
    alpha = check_alpha(alpha)
    sens, spec = _check_targets(sensitivity, specificity)
    unique = list(dict.fromkeys(labels.tolist()))
    with contextlib.suppress(TypeError):
        unique.sort()
    if not unique:
        raise ValidationError("no cases")
    each = alpha / len(unique) if simultaneous else alpha
    per_group: dict[Hashable, ThresholdCalibration | None] = {}
    all_limits: dict[Hashable, dict[str, Guarantee]] = {}
    for g in unique:
        mask = labels == g
        pos, neg = s[mask & (truth == 1)], s[mask & (truth == 0)]
        try:
            limits = _limits(pos, neg, sens, spec, each)
            threshold = _choose(limits, optimize)
        except InfeasibleError:
            per_group[g] = None
            continue
        all_limits[g] = limits
        per_group[g] = ThresholdCalibration(
            threshold=threshold,
            guarantees=limits,
            alpha=each,
            calibration=ConfusionCounts.from_scores(truth[mask], s[mask], threshold),
            naive_threshold=_naive_threshold(pos, neg, sens, spec),
        )
    if len(all_limits) < len(unique):
        missing = [str(g) for g in unique if per_group[g] is None]
        return GroupThresholds(
            threshold=None,
            per_group=per_group,
            alpha=alpha,
            alpha_per_group=each,
            reason="infeasible in subgroup(s) " + ", ".join(missing),
        )
    combined: dict[str, Guarantee] = {}
    if sens is not None:
        combined["sensitivity"] = min(
            (lim["sensitivity"] for lim in all_limits.values()), key=lambda q: q.limit
        )
    if spec is not None:
        combined["specificity"] = max(
            (lim["specificity"] for lim in all_limits.values()), key=lambda q: q.limit
        )
    try:
        common = _choose(combined, optimize)
    except InfeasibleError as exc:
        return GroupThresholds(
            threshold=None,
            per_group=per_group,
            alpha=alpha,
            alpha_per_group=each,
            reason=str(exc),
        )
    return GroupThresholds(threshold=common, per_group=per_group, alpha=alpha, alpha_per_group=each)
