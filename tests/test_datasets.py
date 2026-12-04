from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

import bedside
from bedside.datasets import binormal_separation, simulate_cohort, simulate_scores, true_rates
from bedside.exceptions import ValidationError


def test_binormal_auc():
    y, s = simulate_scores(20000, prevalence=0.5, auc=0.8, seed=0)
    auc = stats.mannwhitneyu(s[y == 1], s[y == 0]).statistic / ((y == 1).sum() * (y == 0).sum())
    assert auc == pytest.approx(0.8, abs=0.01)
    assert y.sum() == 10000
    sens, _ = true_rates(binormal_separation(0.8), 0.8)
    assert sens == pytest.approx(0.5)
    with pytest.raises(ValidationError):
        binormal_separation(0.4)


def test_cohort():
    c = simulate_cohort(500, seed=1)
    assert c.age.min() >= 18
    assert c.age.max() <= 95
    assert set(c.sex) <= {"F", "M"}
    assert c.auc_by_age == {"<80": 0.9, "80+": 0.8}
    assert np.array_equal(c.y_true, simulate_cohort(500, seed=1).y_true)


def test_public_api():
    for name in bedside.__all__:
        assert hasattr(bedside, name), name
    assert bedside.__version__ == "0.1.0"
