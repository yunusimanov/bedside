"""Exact sample size planning for acceptance tests.

The exact binomial test is conservative and its power is not monotone in the
sample size: adding one case can lower the power because the critical count
moves in integer steps (the "sawtooth" of Chernick and Liu, 2002). bedside
therefore computes the power exactly for every candidate size and reports
two answers:

* the *first* size whose power reaches the goal, and
* the *robust* size from which every larger size, up to a checked horizon,
  also reaches the goal. Plan with the robust size, because the realized
  number of positives in a study is random.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any

import numpy as np

from bedside._utils.binomial import binomial_pmf, binomial_sf, critical_value
from bedside._utils.validation import check_alpha, check_count, check_probability
from bedside.exceptions import InfeasibleError, ValidationError
from bedside.validation.acceptance import minimum_trials

__all__ = [
    "SampleSizePlan",
    "StudyPlan",
    "detectable_value",
    "enrolment_size",
    "exact_power",
    "plan_study",
    "sample_size",
]


def exact_power(n: int, expected: float, target: float, alpha: float = 0.05) -> float:
    """Exact power of the one-sided acceptance test with ``n`` trials.

    Parameters
    ----------
    n : int
        Number of trials, for example reference-standard positives.
    expected : float
        Assumed true value of the proportion.
    target : float
        Minimum acceptable value tested against.
    alpha : float
        One-sided significance level.

    Examples
    --------
    >>> round(exact_power(100, 0.95, 0.85), 4)
    0.9369
    """
    n = check_count(n, "n")
    expected = check_probability(expected, "expected")
    target = check_probability(target, "target")
    alpha = check_alpha(alpha)
    if n == 0:
        return 0.0
    return binomial_sf(critical_value(n, target, alpha), n, expected)


def _approximate_n(expected: float, target: float, alpha: float, power: float) -> int:
    z = NormalDist()
    za, zb = z.inv_cdf(1 - alpha), z.inv_cdf(power)
    num = za * math.sqrt(target * (1 - target)) + zb * math.sqrt(expected * (1 - expected))
    return max(1, math.ceil((num / (expected - target)) ** 2))


@dataclass(frozen=True)
class SampleSizePlan:
    """Sample size for one exact acceptance test.

    Attributes
    ----------
    n : int
        Robust size: this and every larger size up to ``horizon`` reach the
        power goal.
    n_first : int
        Smallest size that reaches the power goal.
    power : float
        Exact power at ``n``.
    critical_value : int
        Successes needed out of ``n`` to pass.
    expected, target, alpha, power_goal : float
        The planning assumptions.
    horizon : int
        Largest size checked for the robust answer.
    """

    n: int
    n_first: int
    power: float
    critical_value: int
    expected: float
    target: float
    alpha: float
    power_goal: float
    horizon: int

    @property
    def max_failures(self) -> int:
        """Largest number of failures among ``n`` trials that still passes."""
        return self.n - self.critical_value

    def summary(self) -> str:
        """Return a one-line description."""
        return (
            f"n = {self.n} trials (first size with enough power: {self.n_first}); "
            f"pass with at least {self.critical_value} successes "
            f"(at most {self.max_failures} failures); exact power {self.power:.3f} "
            f"for true value {self.expected:g} against target {self.target:g} "
            f"at one-sided alpha={self.alpha:g}"
        )


def sample_size(
    expected: float,
    target: float,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    max_n: int = 100_000,
) -> SampleSizePlan:
    """Trials needed to demonstrate ``p > target`` when the truth is ``expected``.

    Parameters
    ----------
    expected : float
        Anticipated true value, for example the sensitivity reported in the
        development study. Must exceed ``target``.
    target : float
        Minimum acceptable value.
    alpha : float
        One-sided significance level.
    power : float
        Required probability of passing when the truth is ``expected``.
    max_n : int
        Search limit.

    Returns
    -------
    SampleSizePlan

    Examples
    --------
    >>> plan = sample_size(0.95, 0.85, power=0.8)
    >>> plan.n_first, plan.n, plan.critical_value
    (59, 68, 63)
    """
    expected = check_probability(expected, "expected")
    target = check_probability(target, "target")
    alpha = check_alpha(alpha)
    power = check_probability(power, "power")
    max_n = check_count(max_n, "max_n", 1)
    if expected <= target:
        raise ValidationError("expected must exceed target, otherwise no sample size suffices")
    start = minimum_trials(target, alpha)
    approx = _approximate_n(expected, target, alpha, power)
    horizon = min(max_n, max(2 * approx + 200, start + 200))
    sizes = np.arange(start, horizon + 1)
    powers = np.array([exact_power(int(n), expected, target, alpha) for n in sizes])
    ok = powers >= power
    if not ok.any():
        raise InfeasibleError(f"no size up to {horizon} reaches power {power:g}")
    n_first = int(sizes[np.argmax(ok)])
    bad = np.nonzero(~ok)[0]
    if bad.size and bad[-1] == len(sizes) - 1:
        raise InfeasibleError(f"power is not stable up to {horizon}; increase max_n")
    robust_index = 0 if not bad.size else bad[-1] + 1
    n = int(sizes[robust_index])
    return SampleSizePlan(
        n=n,
        n_first=n_first,
        power=float(powers[robust_index]),
        critical_value=critical_value(n, target, alpha),
        expected=expected,
        target=target,
        alpha=alpha,
        power_goal=power,
        horizon=horizon,
    )


def detectable_value(n: int, target: float, *, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest true value that ``n`` trials detect with the given power.

    Useful when the number of available cases is fixed, for example by a
    retrospective data set.

    Examples
    --------
    >>> round(detectable_value(100, 0.85), 3)
    0.935
    """
    n = check_count(n, "n", 1)
    target = check_probability(target, "target")
    alpha = check_alpha(alpha)
    power = check_probability(power, "power")
    if critical_value(n, target, alpha) > n:
        raise InfeasibleError(
            f"{n} trials cannot demonstrate a value above {target:g}; "
            f"at least {minimum_trials(target, alpha)} are needed"
        )
    lo, hi = target, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if exact_power(n, mid, target, alpha) >= power:
            hi = mid
        else:
            lo = mid
    return hi


def enrolment_size(n_cases: int, prevalence: float, *, assurance: float = 0.9) -> int:
    """Patients to enrol so that at least ``n_cases`` are positive.

    The number of positives among ``N`` consecutive patients is binomial, so
    ``n_cases / prevalence`` falls short about half of the time. This returns
    the smallest ``N`` with ``P(Binomial(N, prevalence) >= n_cases) >=
    assurance``.

    Examples
    --------
    >>> enrolment_size(68, 0.2), enrolment_size(68, 0.2, assurance=0.5)
    (388, 339)
    """
    n_cases = check_count(n_cases, "n_cases")
    prevalence = check_probability(prevalence, "prevalence")
    assurance = check_probability(assurance, "assurance")
    if n_cases == 0:
        return 0
    lo = n_cases
    hi = max(n_cases, math.ceil(n_cases / prevalence))
    while binomial_sf(n_cases, hi, prevalence) < assurance:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if binomial_sf(n_cases, mid, prevalence) >= assurance:
            hi = mid
        else:
            lo = mid + 1
    return lo


@dataclass(frozen=True)
class StudyPlan:
    """A validation study plan for sensitivity and specificity requirements.

    Attributes
    ----------
    plans : dict of str to SampleSizePlan
        Trials needed per requirement (positives for sensitivity, negatives
        for specificity).
    enrolment : int
        Consecutive patients to enrol so that all trial counts are reached
        with probability at least ``assurance``.
    prevalence, assurance, power_goal : float
        The planning assumptions. ``power_goal`` is the joint power: each
        requirement is planned at ``power_goal ** (1 / k)`` for ``k``
        requirements, since all must pass and positives and negatives are
        independent.
    """

    plans: dict[str, SampleSizePlan]
    enrolment: int
    prevalence: float
    assurance: float
    power_goal: float
    joint_power: float = field(default=float("nan"))

    def summary(self) -> str:
        """Return a multi-line description."""
        lines = [f"{metric}: {plan.summary()}" for metric, plan in self.plans.items()]
        lines.append(
            f"enrol {self.enrolment} consecutive patients (prevalence {self.prevalence:g}) "
            f"to reach these counts with probability {self.assurance:g}; joint power "
            f"{self.joint_power:.3f}"
        )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary."""
        return {
            "enrolment": self.enrolment,
            "prevalence": self.prevalence,
            "assurance": self.assurance,
            "power_goal": self.power_goal,
            "joint_power": self.joint_power,
            "requirements": {
                m: {
                    "expected": p.expected,
                    "target": p.target,
                    "trials": p.n,
                    "critical_value": p.critical_value,
                    "power": p.power,
                }
                for m, p in self.plans.items()
            },
        }


def _joint_assurance(n: int, prevalence: float, n_pos: int, n_neg: int) -> float:
    pmf = binomial_pmf(n, prevalence)
    k = np.arange(n + 1)
    return float(pmf[(k >= n_pos) & (n - k >= n_neg)].sum())


def plan_study(
    requirements: Mapping[str, tuple[float, float]],
    *,
    prevalence: float,
    alpha: float = 0.05,
    power: float = 0.8,
    assurance: float = 0.9,
) -> StudyPlan:
    """Plan a prospective validation study with consecutive enrolment.

    Parameters
    ----------
    requirements : mapping
        ``{"sensitivity": (expected, target), "specificity": (expected,
        target)}``; either key may be omitted.
    prevalence : float
        Expected proportion of reference-standard positives.
    alpha : float
        One-sided significance level of each test.
    power : float
        Probability that *all* requirements pass when the expected values
        are true.
    assurance : float
        Probability that enrolment yields enough positives and negatives.

    Examples
    --------
    >>> plan = plan_study(
    ...     {"sensitivity": (0.95, 0.85), "specificity": (0.9, 0.8)}, prevalence=0.2
    ... )
    >>> plan.plans["sensitivity"].n, plan.plans["specificity"].n, plan.enrolment
    (85, 124, 479)
    """
    if not isinstance(requirements, Mapping) or not requirements:
        raise ValidationError("requirements must be a non-empty mapping")
    allowed = ("sensitivity", "specificity")
    for metric in requirements:
        if metric not in allowed:
            raise ValidationError(
                f"planning supports {allowed}; {metric!r} depends on prevalence and "
                "cannot be planned by trial counts"
            )
    prevalence = check_probability(prevalence, "prevalence")
    power = check_probability(power, "power")
    assurance = check_probability(assurance, "assurance")
    per_test_power = power ** (1.0 / len(requirements))
    plans = {
        metric: sample_size(exp, tgt, alpha=alpha, power=per_test_power)
        for metric, (exp, tgt) in requirements.items()
    }
    n_pos = plans["sensitivity"].n if "sensitivity" in plans else 0
    n_neg = plans["specificity"].n if "specificity" in plans else 0
    lo = n_pos + n_neg
    hi = max(lo, 1)
    while _joint_assurance(hi, prevalence, n_pos, n_neg) < assurance:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if _joint_assurance(mid, prevalence, n_pos, n_neg) >= assurance:
            hi = mid
        else:
            lo = mid + 1
    joint = float(np.prod([p.power for p in plans.values()]))
    return StudyPlan(
        plans=plans,
        enrolment=lo,
        prevalence=prevalence,
        assurance=assurance,
        power_goal=power,
        joint_power=joint,
    )
