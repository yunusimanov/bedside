from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from bedside import acceptance_test, minimum_trials
from bedside.exceptions import ValidationError


@pytest.mark.parametrize(
    ("target", "alpha"), [(0.95, 0.05), (0.9, 0.05), (0.8, 0.01), (0.99, 0.05)]
)
def test_minimum_trials_is_the_exact_zero_failure_size(target, alpha):
    n = minimum_trials(target, alpha)
    assert target**n <= alpha < target ** (n - 1)
    assert n == math.ceil(math.log(alpha) / math.log(target))


def test_rule_of_three_values():
    assert minimum_trials(0.95) == 59
    assert minimum_trials(0.9) == 29


@pytest.mark.parametrize("n", [10, 29, 30, 100, 250])
@pytest.mark.parametrize("target", [0.8, 0.9, 0.95])
def test_type_one_error_is_controlled_exactly(n, target):
    # Probability of passing when the truth sits exactly on the target.
    pmf = stats.binom.pmf(np.arange(n + 1), n, target)
    passing = np.array([acceptance_test(x, n, target).passed for x in range(n + 1)])
    assert pmf[passing].sum() <= 0.05 + 1e-12


def test_lower_bound_and_pvalue_agree(rng):
    for _ in range(300):
        n = int(rng.integers(1, 400))
        x = int(rng.integers(0, n + 1))
        target = float(rng.uniform(0.3, 0.98))
        t = acceptance_test(x, n, target)
        assert t.passed == (t.lower_bound > target) or abs(t.lower_bound - target) < 1e-9
        assert t.p_value == pytest.approx(stats.binom.sf(x - 1, n, target), abs=1e-11)


def test_status_values():
    assert acceptance_test(179, 190, 0.9).status == "pass"
    assert acceptance_test(178, 190, 0.9).status == "fail"
    assert acceptance_test(28, 28, 0.9).status == "insufficient"
    assert acceptance_test(29, 29, 0.9).status == "pass"
    empty = acceptance_test(0, 0, 0.9, metric="ppv")
    assert empty.status == "insufficient"
    assert math.isnan(empty.estimate)
    assert "no trials" in empty.summary()
    assert acceptance_test(29, 29, 0.9).trials_needed_for_perfect_pass == 29


def test_summary_mentions_decision():
    text = acceptance_test(179, 190, 0.9, metric="sensitivity").summary()
    assert text.startswith("sensitivity: 179/190")
    assert "PASS" in text


@pytest.mark.parametrize(
    ("args", "kwargs"),
    [
        ((5, 4, 0.9), {}),
        ((-1, 4, 0.9), {}),
        ((1, 4, 1.0), {}),
        ((1, 4, 0.9), {"alpha": 0.6}),
        ((1, 4, 0.9), {"alpha": True}),
        ((1.5, 4, 0.9), {}),
        ((1, 4, "0.9"), {}),
    ],
)
def test_invalid_arguments(args, kwargs):
    with pytest.raises(ValidationError):
        acceptance_test(*args, **kwargs)
