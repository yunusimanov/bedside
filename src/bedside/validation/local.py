"""Local validation of a binary index test against pre-specified requirements."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from numpy.typing import ArrayLike

from bedside._utils.validation import check_alpha, check_probability
from bedside.exceptions import ValidationError
from bedside.validation.acceptance import AcceptanceTest, acceptance_test
from bedside.validation.confusion import METRICS, ConfusionCounts

__all__ = ["ValidationResult", "validate", "validate_counts"]


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of a local validation against several requirements.

    Attributes
    ----------
    counts : ConfusionCounts
        The 2 x 2 table.
    tests : dict of str to AcceptanceTest
        One exact acceptance test per requirement.
    alpha : float
        Significance level of every test and of the overall decision.
    threshold : float or None
        Score threshold used to dichotomize, when scores were given.
    estimates : dict of str to AcceptanceTest
        Exact estimates and intervals for all five measures, including
        those without a requirement, for complete reporting.
    """

    counts: ConfusionCounts
    tests: dict[str, AcceptanceTest]
    alpha: float
    threshold: float | None = None
    estimates: dict[str, AcceptanceTest] = field(default_factory=dict, repr=False)

    @property
    def accepted(self) -> bool:
        """Whether every requirement is demonstrated.

        Requiring all tests to pass is an intersection-union test: the
        overall decision has level ``alpha`` without any multiplicity
        adjustment, because a wrong acceptance needs every individual test
        to be wrong (Berger, 1982).
        """
        return all(t.passed for t in self.tests.values())

    @property
    def status(self) -> str:
        """``"accepted"``, ``"rejected"`` or ``"insufficient"``.

        ``"insufficient"`` means that at least one requirement could not be
        demonstrated even with a perfect result, so the study was too small.
        """
        if self.accepted:
            return "accepted"
        if any(t.status == "insufficient" for t in self.tests.values()):
            return "insufficient"
        return "rejected"

    def summary(self) -> str:
        """Return a multi-line text summary."""
        c = self.counts
        lines = [
            f"cases: {c.n} ({c.n_positive} positive, {c.n_negative} negative)",
            f"2x2 table: TP={c.tp} FN={c.fn} TN={c.tn} FP={c.fp}",
        ]
        if self.threshold is not None:
            lines.append(f"threshold: score >= {self.threshold:g} is positive")
        lines.extend(t.summary() for t in self.tests.values())
        lines.append(
            f"decision: {self.status.upper()} (each test one-sided at alpha={self.alpha:g})"
        )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary."""
        return {
            "counts": self.counts.to_dict(),
            "threshold": self.threshold,
            "alpha": self.alpha,
            "status": self.status,
            "requirements": {
                m: {
                    "target": t.target,
                    "successes": t.successes,
                    "trials": t.trials,
                    "estimate": t.estimate,
                    "lower_bound": t.lower_bound,
                    "ci": list(t.ci),
                    "p_value": t.p_value,
                    "status": t.status,
                }
                for m, t in self.tests.items()
            },
        }


def _check_requirements(requirements: Mapping[str, float]) -> dict[str, float]:
    if not isinstance(requirements, Mapping) or not requirements:
        raise ValidationError(
            "requirements must be a non-empty mapping such as {'sensitivity': 0.9}"
        )
    out = {}
    for metric, target in requirements.items():
        if metric not in METRICS:
            raise ValidationError(f"unknown metric {metric!r}; choose from {METRICS}")
        out[metric] = check_probability(target, f"requirements[{metric!r}]")
    return out


def validate_counts(
    counts: ConfusionCounts,
    requirements: Mapping[str, float],
    *,
    alpha: float = 0.05,
    threshold: float | None = None,
) -> ValidationResult:
    """Test pre-specified requirements on a given 2 x 2 table.

    Examples
    --------
    >>> counts = ConfusionCounts(tp=181, fn=9, tn=400, fp=60)
    >>> result = validate_counts(counts, {"sensitivity": 0.9, "specificity": 0.8})
    >>> result.status, result.tests["specificity"].status
    ('accepted', 'pass')
    """
    reqs = _check_requirements(requirements)
    alpha = check_alpha(alpha)
    tests = {}
    for metric, target in reqs.items():
        x, n = counts.counts(metric)
        tests[metric] = acceptance_test(x, n, target, alpha=alpha, metric=metric)
    estimates = {}
    for metric in METRICS:
        x, n = counts.counts(metric)
        estimates[metric] = acceptance_test(x, n, 0.5, alpha=alpha, metric=metric)
    return ValidationResult(
        counts=counts, tests=tests, alpha=alpha, threshold=threshold, estimates=estimates
    )


def validate(
    y_true: ArrayLike,
    y_pred: ArrayLike | None = None,
    *,
    scores: ArrayLike | None = None,
    threshold: float | None = None,
    requirements: Mapping[str, float],
    alpha: float = 0.05,
) -> ValidationResult:
    """Validate an index test locally against pre-specified requirements.

    Give either binary results ``y_pred`` or ``scores`` with a
    ``threshold`` fixed before looking at the validation data. A threshold
    tuned on the same data invalidates the test; use
    :func:`bedside.calibrate_threshold` on separate calibration data.

    Parameters
    ----------
    y_true : array-like of {0, 1}
        Reference standard.
    y_pred : array-like of {0, 1}, optional
        Index test results.
    scores : array-like of float, optional
        Model scores; a score at or above ``threshold`` is positive.
    threshold : float, optional
        Required with ``scores``.
    requirements : mapping of str to float
        Minimum acceptable values, for example
        ``{"sensitivity": 0.9, "specificity": 0.8}``. Allowed keys are
        ``sensitivity``, ``specificity``, ``ppv``, ``npv`` and ``accuracy``.
    alpha : float
        One-sided significance level of each test and of the overall
        decision.

    Returns
    -------
    ValidationResult

    Examples
    --------
    >>> y_true = [1] * 60 + [0] * 140
    >>> y_pred = [1] * 59 + [0] * 1 + [0] * 120 + [1] * 20
    >>> result = validate(y_true, y_pred, requirements={"sensitivity": 0.9})
    >>> result.accepted
    True
    """
    if (y_pred is None) == (scores is None):
        raise ValidationError("give exactly one of y_pred and scores")
    if scores is not None:
        if threshold is None:
            raise ValidationError("a threshold is required with scores")
        counts = ConfusionCounts.from_scores(y_true, scores, threshold)
    else:
        if threshold is not None:
            raise ValidationError("threshold is only used together with scores")
        assert y_pred is not None
        counts = ConfusionCounts.from_predictions(y_true, y_pred)
    return validate_counts(counts, requirements, alpha=alpha, threshold=threshold)
