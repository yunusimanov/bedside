"""Confusion matrix counts and the proportions derived from them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from numpy.typing import ArrayLike

from bedside._utils.validation import as_binary, as_scores, check_count, check_same_length
from bedside.exceptions import ValidationError

__all__ = ["METRICS", "ConfusionCounts", "Metric"]

Metric = Literal["sensitivity", "specificity", "ppv", "npv", "accuracy"]
METRICS: tuple[str, ...] = ("sensitivity", "specificity", "ppv", "npv", "accuracy")

_DESCRIPTIONS = {
    "sensitivity": "true positives among reference-standard positives",
    "specificity": "true negatives among reference-standard negatives",
    "ppv": "reference-standard positives among positive results",
    "npv": "reference-standard negatives among negative results",
    "accuracy": "correct results among all cases",
}


@dataclass(frozen=True)
class ConfusionCounts:
    """The 2 x 2 table of an index test against the reference standard.

    Attributes
    ----------
    tp, fn, tn, fp : int
        True positives, false negatives, true negatives, false positives.

    Examples
    --------
    >>> c = ConfusionCounts(tp=90, fn=10, tn=160, fp=40)
    >>> c.proportion("sensitivity"), c.proportion("specificity")
    (0.9, 0.8)
    >>> c.counts("ppv")
    (90, 130)
    """

    tp: int
    fn: int
    tn: int
    fp: int

    def __post_init__(self) -> None:
        for name in ("tp", "fn", "tn", "fp"):
            check_count(getattr(self, name), name)

    @classmethod
    def from_predictions(cls, y_true: ArrayLike, y_pred: ArrayLike) -> ConfusionCounts:
        """Build the table from reference labels and binary index test results."""
        truth = as_binary(y_true, "y_true")
        pred = as_binary(y_pred, "y_pred")
        check_same_length(y_true=truth, y_pred=pred)
        return cls(
            tp=int(((truth == 1) & (pred == 1)).sum()),
            fn=int(((truth == 1) & (pred == 0)).sum()),
            tn=int(((truth == 0) & (pred == 0)).sum()),
            fp=int(((truth == 0) & (pred == 1)).sum()),
        )

    @classmethod
    def from_scores(cls, y_true: ArrayLike, scores: ArrayLike, threshold: float) -> ConfusionCounts:
        """Build the table from scores; a score at or above ``threshold`` is positive."""
        s = as_scores(scores)
        return cls.from_predictions(y_true, (s >= threshold).astype(int))

    @property
    def n(self) -> int:
        """Total number of cases."""
        return self.tp + self.fn + self.tn + self.fp

    @property
    def n_positive(self) -> int:
        """Reference-standard positives."""
        return self.tp + self.fn

    @property
    def n_negative(self) -> int:
        """Reference-standard negatives."""
        return self.tn + self.fp

    @property
    def prevalence(self) -> float:
        """Proportion of reference-standard positives, ``nan`` for an empty table."""
        return self.n_positive / self.n if self.n else float("nan")

    def counts(self, metric: str) -> tuple[int, int]:
        """Return ``(successes, trials)`` of a metric.

        Each metric is a binomial proportion conditional on the number of
        trials, which is what makes exact Clopper-Pearson inference valid.
        """
        if metric == "sensitivity":
            return self.tp, self.tp + self.fn
        if metric == "specificity":
            return self.tn, self.tn + self.fp
        if metric == "ppv":
            return self.tp, self.tp + self.fp
        if metric == "npv":
            return self.tn, self.tn + self.fn
        if metric == "accuracy":
            return self.tp + self.tn, self.n
        raise ValidationError(f"metric must be one of {METRICS}, got {metric!r}")

    def proportion(self, metric: str) -> float:
        """Return the observed value of a metric, ``nan`` without trials."""
        x, n = self.counts(metric)
        return x / n if n else float("nan")

    @staticmethod
    def describe(metric: str) -> str:
        """Return a short definition of a metric."""
        if metric not in _DESCRIPTIONS:
            raise ValidationError(f"metric must be one of {METRICS}, got {metric!r}")
        return _DESCRIPTIONS[metric]

    def to_dict(self) -> dict[str, int]:
        """Return the four counts as a dictionary."""
        return {"tp": self.tp, "fn": self.fn, "tn": self.tn, "fp": self.fp}
