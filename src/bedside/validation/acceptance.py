"""Exact acceptance tests for a single proportion.

A local validation study usually has to show that a performance measure is
*above* a pre-specified minimum, for example "sensitivity of at least 90 %".
The matching hypothesis test is one-sided:

    H0: p <= target    against    H1: p > target.

bedside uses the exact binomial test, whose p-value is ``P(X >= x)`` under
``p = target``, and reports the one-sided Clopper-Pearson lower confidence
bound. The two always agree: the test rejects at level ``alpha`` exactly when
the ``1 - alpha`` lower bound exceeds the target. No normal approximation is
involved, so the error rate is controlled at every sample size, including
the small positive counts typical of local validation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from bedside._utils.binomial import binomial_sf, clopper_pearson, clopper_pearson_lower
from bedside._utils.validation import check_alpha, check_count, check_probability
from bedside.exceptions import ValidationError

__all__ = ["AcceptanceTest", "Status", "acceptance_test", "minimum_trials"]

Status = Literal["pass", "fail", "insufficient"]


def minimum_trials(target: float, alpha: float = 0.05) -> int:
    """Smallest number of trials for which a perfect result can pass.

    With ``n`` trials and no failures the p-value is ``target ** n``, so at
    least ``log(alpha) / log(target)`` trials are needed. This is the exact
    form of the "rule of three".

    Examples
    --------
    >>> minimum_trials(0.95), minimum_trials(0.9), minimum_trials(0.8)
    (59, 29, 14)
    """
    target = check_probability(target, "target")
    alpha = check_alpha(alpha)
    n = math.ceil(math.log(alpha) / math.log(target))
    while target**n > alpha:  # guard against rounding in the logarithms
        n += 1
    while n > 1 and target ** (n - 1) <= alpha:
        n -= 1
    return n


@dataclass(frozen=True)
class AcceptanceTest:
    """Result of an exact one-sided acceptance test.

    Attributes
    ----------
    metric : str
        Name of the measure, for example ``"sensitivity"``.
    successes, trials : int
        Observed count and number of trials.
    target : float
        Minimum acceptable value.
    alpha : float
        Significance level of the one-sided test.
    estimate : float
        Observed proportion, ``nan`` without trials.
    lower_bound : float
        One-sided ``1 - alpha`` Clopper-Pearson lower confidence bound.
    ci : tuple of float
        Two-sided ``1 - alpha`` Clopper-Pearson interval, for reporting.
    p_value : float
        Exact p-value ``P(X >= successes | p = target)``.
    status : {"pass", "fail", "insufficient"}
        ``"pass"`` when ``p_value <= alpha``. ``"insufficient"`` when the test
        could not pass even with no failures, because there are fewer than
        :func:`minimum_trials` trials. ``"fail"`` otherwise.
    """

    metric: str
    successes: int
    trials: int
    target: float
    alpha: float
    estimate: float
    lower_bound: float
    ci: tuple[float, float]
    p_value: float
    status: Status

    @property
    def passed(self) -> bool:
        """Whether the requirement is demonstrated at level ``alpha``."""
        return self.status == "pass"

    @property
    def trials_needed_for_perfect_pass(self) -> int:
        """Trials needed so that a result without failures would pass."""
        return minimum_trials(self.target, self.alpha)

    def summary(self) -> str:
        """Return a one-line description."""
        if self.trials == 0:
            return f"{self.metric}: no trials, requirement >= {self.target:g} not assessable"
        lo, hi = self.ci
        conf = round(100 * (1 - self.alpha))
        return (
            f"{self.metric}: {self.successes}/{self.trials} = {self.estimate:.3f} "
            f"({conf}% CI {lo:.3f} to {hi:.3f}); one-sided {conf}% lower bound "
            f"{self.lower_bound:.3f} vs target {self.target:g}; p = {self.p_value:.4g}; "
            f"{self.status.upper()}"
        )


def acceptance_test(
    successes: int,
    trials: int,
    target: float,
    *,
    alpha: float = 0.05,
    metric: str = "proportion",
) -> AcceptanceTest:
    """Exact test that a proportion exceeds a minimum acceptable value.

    Parameters
    ----------
    successes, trials : int
        For sensitivity: true positives and reference-standard positives.
    target : float
        Minimum acceptable value, strictly between 0 and 1.
    alpha : float
        One-sided significance level, at most 0.5.
    metric : str
        Label used in summaries.

    Examples
    --------
    178 of 190 positives detected (93.7 %) does not demonstrate a
    sensitivity above 90 % at the 5 % level, but 179 does:

    >>> t = acceptance_test(178, 190, 0.9, metric="sensitivity")
    >>> t.status, round(t.lower_bound, 3), round(t.p_value, 4)
    ('fail', 0.9, 0.0515)
    >>> acceptance_test(179, 190, 0.9).status
    'pass'
    >>> acceptance_test(20, 20, 0.9).status
    'insufficient'
    """
    trials = check_count(trials, "trials")
    successes = check_count(successes, "successes")
    if successes > trials:
        raise ValidationError(f"successes ({successes}) cannot exceed trials ({trials})")
    target = check_probability(target, "target")
    alpha = check_alpha(alpha)
    if trials == 0:
        return AcceptanceTest(
            metric=metric,
            successes=0,
            trials=0,
            target=target,
            alpha=alpha,
            estimate=float("nan"),
            lower_bound=0.0,
            ci=(0.0, 1.0),
            p_value=1.0,
            status="insufficient",
        )
    p_value = binomial_sf(successes, trials, target)
    if p_value <= alpha:
        status: Status = "pass"
    elif target**trials > alpha:
        status = "insufficient"
    else:
        status = "fail"
    return AcceptanceTest(
        metric=metric,
        successes=successes,
        trials=trials,
        target=target,
        alpha=alpha,
        estimate=successes / trials,
        lower_bound=clopper_pearson_lower(successes, trials, alpha),
        ci=clopper_pearson(successes, trials, alpha),
        p_value=p_value,
        status=status,
    )
