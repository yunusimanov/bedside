from __future__ import annotations

import json

import numpy as np
import pytest
from scipy import stats

from bedside import detectable_value, enrolment_size, exact_power, plan_study, sample_size
from bedside.exceptions import InfeasibleError, ValidationError


def scipy_power(n, expected, target, alpha=0.05):
    c = next(c for c in range(n + 2) if stats.binom.sf(c - 1, n, target) <= alpha)
    return stats.binom.sf(c - 1, n, expected)


@pytest.mark.parametrize(
    ("expected", "target"), [(0.95, 0.85), (0.9, 0.8), (0.97, 0.9), (0.8, 0.7)]
)
def test_power_and_sizes_match_brute_force(expected, target):
    plan = sample_size(expected, target, power=0.8)
    powers = {n: scipy_power(n, expected, target) for n in range(1, plan.horizon + 1)}
    assert plan.n_first == min(n for n, p in powers.items() if p >= 0.8)
    assert plan.n == max(n for n, p in powers.items() if p < 0.8) + 1
    assert plan.power == pytest.approx(powers[plan.n], abs=1e-10)
    assert exact_power(plan.n, expected, target) == pytest.approx(powers[plan.n], abs=1e-10)
    assert plan.max_failures == plan.n - plan.critical_value
    assert "trials" in plan.summary()


def test_sawtooth_is_real():
    sizes = range(40, 120)
    p = np.array([exact_power(n, 0.95, 0.85) for n in sizes])
    assert np.any(np.diff(p) < 0)
    assert exact_power(0, 0.95, 0.85) == 0.0


def test_detectable_value():
    v = detectable_value(100, 0.85)
    assert exact_power(100, v, 0.85) >= 0.8
    assert exact_power(100, v - 0.002, 0.85) < 0.8
    with pytest.raises(InfeasibleError, match="at least 29"):
        detectable_value(20, 0.9)


def test_enrolment_size():
    n = enrolment_size(68, 0.2)
    assert stats.binom.sf(67, n, 0.2) >= 0.9 > stats.binom.sf(67, n - 1, 0.2)
    assert enrolment_size(0, 0.2) == 0
    assert enrolment_size(10, 0.01, assurance=0.99) > 1000


def test_plan_study():
    plan = plan_study({"sensitivity": (0.95, 0.85), "specificity": (0.9, 0.8)}, prevalence=0.2)
    assert plan.joint_power >= 0.8
    n_pos, n_neg = plan.plans["sensitivity"].n, plan.plans["specificity"].n
    k = np.arange(plan.enrolment + 1)
    pmf = stats.binom.pmf(k, plan.enrolment, 0.2)
    assert pmf[(k >= n_pos) & (plan.enrolment - k >= n_neg)].sum() >= 0.9
    assert "enrol" in plan.summary()
    json.dumps(plan.to_dict())
    single = plan_study({"specificity": (0.9, 0.8)}, prevalence=0.5)
    assert single.plans["specificity"].power_goal == pytest.approx(0.8)


@pytest.mark.parametrize(
    "call",
    [
        lambda: sample_size(0.8, 0.9),
        lambda: sample_size(0.95, 0.9, power=1.0),
        lambda: plan_study({}, prevalence=0.2),
        lambda: plan_study({"ppv": (0.9, 0.8)}, prevalence=0.2),
        lambda: exact_power(-1, 0.9, 0.8),
    ],
)
def test_invalid(call):
    with pytest.raises(ValidationError):
        call()


def test_search_limit():
    with pytest.raises(InfeasibleError):
        sample_size(0.9001, 0.9, max_n=200)
