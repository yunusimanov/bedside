"""Validation in subgroups such as age bands, sex or sites."""

from __future__ import annotations

import contextlib
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from bedside._utils.validation import (
    as_binary,
    as_groups,
    as_scores,
    check_alpha,
    check_same_length,
)
from bedside.exceptions import ValidationError
from bedside.validation.confusion import ConfusionCounts
from bedside.validation.local import ValidationResult, validate_counts

__all__ = ["SubgroupValidation", "adjust_pvalues", "age_bands", "validate_subgroups"]

Adjustment = Literal["holm", "bonferroni", "none"]


def age_bands(ages: ArrayLike, edges: Sequence[float] = (18, 40, 65, 80)) -> NDArray[np.object_]:
    """Return age band labels such as ``"<18"``, ``"18-39"``, ``"80+"``.

    Parameters
    ----------
    ages : array-like of float
        Ages in years.
    edges : sequence of float
        Increasing lower limits of the bands after the first.

    Examples
    --------
    >>> list(age_bands([5, 18, 39.5, 70, 91]))
    ['<18', '18-39', '18-39', '65-79', '80+']
    """
    a = as_scores(ages, "ages")
    cuts = [float(e) for e in edges]
    if not cuts or any(b <= a_ for a_, b in pairwise(cuts)):
        raise ValidationError("edges must be a non-empty increasing sequence")

    def fmt(x: float) -> str:
        return str(int(x)) if float(x).is_integer() else f"{x:g}"

    labels = [f"<{fmt(cuts[0])}"]
    for lo, hi in pairwise(cuts):
        upper = hi - 1 if float(hi).is_integer() and float(lo).is_integer() else hi
        labels.append(f"{fmt(lo)}-{fmt(upper)}")
    labels.append(f"{fmt(cuts[-1])}+")
    idx = np.searchsorted(np.asarray(cuts), a, side="right")
    return np.asarray([labels[i] for i in idx], dtype=object)


def adjust_pvalues(
    pvalues: Mapping[Hashable, float], method: Adjustment = "holm"
) -> dict[Hashable, float]:
    """Adjust p-values for multiple claims, controlling the familywise error rate.

    Examples
    --------
    >>> adjust_pvalues({"a": 0.01, "b": 0.04, "c": 0.03})
    {'a': 0.03, 'b': 0.06, 'c': 0.06}
    """
    if method not in ("holm", "bonferroni", "none"):
        raise ValidationError(f"method must be 'holm', 'bonferroni' or 'none', got {method!r}")
    keys = list(pvalues)
    m = len(keys)
    if method == "none" or m == 0:
        return dict(pvalues)
    if method == "bonferroni":
        return {k: min(1.0, m * pvalues[k]) for k in keys}
    order = sorted(keys, key=lambda k: pvalues[k])
    adjusted: dict[Hashable, float] = {}
    running = 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[k]))
        adjusted[k] = running
    return {k: round(adjusted[k], 15) for k in keys}


@dataclass(frozen=True)
class SubgroupValidation:
    """Validation overall and in each subgroup.

    Two different questions are answered:

    * :attr:`accepted_everywhere`: does the test meet every requirement in
      every subgroup? Requiring all tests to pass is an intersection-union
      test, valid at level ``alpha`` without adjustment.
    * :attr:`group_passed`: in which subgroups is each requirement met? These
      are separate claims, so their p-values are adjusted across subgroups
      (Holm by default) to keep the chance of any false claim below
      ``alpha``.

    Attributes
    ----------
    overall : ValidationResult
        The validation on all cases.
    groups : dict
        One :class:`ValidationResult` per subgroup (unadjusted).
    adjusted_pvalues : dict
        For each subgroup and requirement, the p-value adjusted across
        subgroups.
    adjustment : str
        The adjustment method.
    """

    overall: ValidationResult
    groups: dict[Hashable, ValidationResult]
    adjusted_pvalues: dict[Hashable, dict[str, float]]
    adjustment: str

    @property
    def alpha(self) -> float:
        """Significance level."""
        return self.overall.alpha

    @property
    def accepted_everywhere(self) -> bool:
        """Whether every requirement passes overall and in every subgroup."""
        return self.overall.accepted and all(r.accepted for r in self.groups.values())

    @property
    def group_passed(self) -> dict[Hashable, bool]:
        """Per subgroup: all requirements pass after adjustment across subgroups."""
        return {
            g: all(p <= self.alpha for p in pv.values()) for g, pv in self.adjusted_pvalues.items()
        }

    @property
    def insufficient_groups(self) -> list[Hashable]:
        """Subgroups too small to demonstrate some requirement at all."""
        return [g for g, r in self.groups.items() if r.status == "insufficient"]

    def summary(self) -> str:
        """Return a table with one row per subgroup and requirement."""
        metrics = list(self.overall.tests)
        header = f"{'group':>14s} {'n':>6s} " + " ".join(
            f"{m[:11]:>11s} {'lower':>6s} {'adj p':>7s}" for m in metrics
        )
        rows = [header]

        def row(name: str, result: ValidationResult, pv: Mapping[str, float]) -> str:
            cells = []
            for m in metrics:
                t = result.tests[m]
                est = "n/a" if t.trials == 0 else f"{t.successes}/{t.trials}"
                cells.append(f"{est:>11s} {t.lower_bound:6.3f} {pv[m]:7.4f}")
            return f"{name[:14]:>14s} {result.counts.n:6d} " + " ".join(cells)

        rows.append(
            row("overall", self.overall, {m: t.p_value for m, t in self.overall.tests.items()})
        )
        for g, r in self.groups.items():
            rows.append(row(str(g), r, self.adjusted_pvalues[g]))
        rows.append(
            f"accepted in every subgroup: {self.accepted_everywhere} "
            f"(intersection-union test at alpha={self.alpha:g}); "
            f"p-values adjusted across subgroups with {self.adjustment}"
        )
        return "\n".join(rows)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary."""
        return {
            "overall": self.overall.to_dict(),
            "groups": {str(g): r.to_dict() for g, r in self.groups.items()},
            "adjusted_pvalues": {str(g): pv for g, pv in self.adjusted_pvalues.items()},
            "adjustment": self.adjustment,
            "accepted_everywhere": self.accepted_everywhere,
            "group_passed": {str(g): ok for g, ok in self.group_passed.items()},
        }


def validate_subgroups(
    y_true: ArrayLike,
    y_pred: ArrayLike | None = None,
    *,
    groups: ArrayLike | Sequence[Hashable],
    scores: ArrayLike | None = None,
    threshold: float | None = None,
    requirements: Mapping[str, float],
    alpha: float = 0.05,
    adjustment: Adjustment = "holm",
) -> SubgroupValidation:
    """Validate overall and within each subgroup.

    Parameters
    ----------
    y_true, y_pred, scores, threshold, requirements, alpha
        As in :func:`bedside.validate`.
    groups : array-like
        Subgroup label of each case, for example from :func:`age_bands`.
    adjustment : {"holm", "bonferroni", "none"}
        Multiplicity adjustment across subgroups for the per-group claims.

    Examples
    --------
    >>> from bedside.datasets import simulate_cohort
    >>> cohort = simulate_cohort(3000, prevalence=0.2, seed=3)
    >>> result = validate_subgroups(
    ...     cohort.y_true, scores=cohort.scores, threshold=0.0,
    ...     groups=age_bands(cohort.age), requirements={"sensitivity": 0.8},
    ... )
    >>> sorted(result.groups)
    ['18-39', '40-64', '65-79', '80+']
    """
    if (y_pred is None) == (scores is None):
        raise ValidationError("give exactly one of y_pred and scores")
    truth = as_binary(y_true, "y_true")
    labels = as_groups(groups)
    if scores is not None:
        if threshold is None:
            raise ValidationError("a threshold is required with scores")
        pred = (as_scores(scores) >= threshold).astype(int)
    else:
        if threshold is not None:
            raise ValidationError("threshold is only used together with scores")
        assert y_pred is not None
        pred = as_binary(y_pred, "y_pred")
    check_same_length(y_true=truth, prediction=pred, groups=labels)
    alpha = check_alpha(alpha)
    overall = validate_counts(
        ConfusionCounts.from_predictions(truth, pred),
        requirements,
        alpha=alpha,
        threshold=threshold,
    )
    unique = list(dict.fromkeys(labels.tolist()))
    with contextlib.suppress(TypeError):
        unique.sort()
    results: dict[Hashable, ValidationResult] = {}
    for g in unique:
        mask = labels == g
        counts = ConfusionCounts.from_predictions(truth[mask], pred[mask])
        results[g] = validate_counts(counts, requirements, alpha=alpha, threshold=threshold)
    adjusted: dict[Hashable, dict[str, float]] = {g: {} for g in unique}
    for metric in overall.tests:
        raw = {g: results[g].tests[metric].p_value for g in unique}
        for g, p in adjust_pvalues(raw, adjustment).items():
            adjusted[g][metric] = p
    return SubgroupValidation(
        overall=overall, groups=results, adjusted_pvalues=adjusted, adjustment=adjustment
    )
