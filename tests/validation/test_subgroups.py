from __future__ import annotations

import json

import numpy as np
import pytest

from bedside import adjust_pvalues, age_bands, validate_subgroups
from bedside.datasets import simulate_cohort
from bedside.exceptions import ValidationError


def test_age_bands():
    labels = age_bands([0, 17.9, 18, 39, 40, 64.5, 65, 79, 80, 104])
    assert list(labels) == [
        "<18",
        "<18",
        "18-39",
        "18-39",
        "40-64",
        "40-64",
        "65-79",
        "65-79",
        "80+",
        "80+",
    ]
    assert list(age_bands([10, 50], edges=[45.5])) == ["<45.5", "45.5+"]
    assert list(age_bands([1, 2.5, 4], edges=[2, 3.5])) == ["<2", "2-3.5", "3.5+"]
    with pytest.raises(ValidationError):
        age_bands([1], edges=[])
    with pytest.raises(ValidationError):
        age_bands([1], edges=[5, 5])


def test_holm_and_bonferroni():
    p = {"a": 0.01, "b": 0.04, "c": 0.03}
    assert adjust_pvalues(p, "holm") == {"a": 0.03, "b": 0.06, "c": 0.06}
    assert adjust_pvalues(p, "bonferroni") == pytest.approx({"a": 0.03, "b": 0.12, "c": 0.09})
    assert adjust_pvalues(p, "none") == p
    assert adjust_pvalues({}, "holm") == {}
    with pytest.raises(ValidationError):
        adjust_pvalues(p, "bh")  # type: ignore[arg-type]


def test_weak_subgroup_is_detected():
    cohort = simulate_cohort(20000, prevalence=0.2, auc=0.95, elderly_auc=0.7, seed=4)
    result = validate_subgroups(
        cohort.y_true,
        scores=cohort.scores,
        threshold=0.8,
        groups=age_bands(cohort.age),
        requirements={"sensitivity": 0.82},
    )
    assert result.overall.accepted
    assert not result.accepted_everywhere
    passed = result.group_passed
    assert passed["18-39"]
    assert passed["40-64"]
    assert not passed["80+"]
    text = result.summary()
    assert "80+" in text
    assert "intersection-union" in text
    json.dumps(result.to_dict())


def test_insufficient_groups_and_predictions():
    y = np.array([1] * 40 + [0] * 40 + [1] * 5 + [0] * 5)
    pred = y.copy()
    groups = ["big"] * 80 + ["small"] * 10
    r = validate_subgroups(
        y, pred, groups=groups, requirements={"sensitivity": 0.9}, adjustment="none"
    )
    assert r.insufficient_groups == ["small"]
    assert r.adjustment == "none"
    assert r.alpha == 0.05


def test_unsortable_group_labels():
    y = [1, 0, 1, 0]
    r = validate_subgroups(y, y, groups=[1, "a", 1, "a"], requirements={"accuracy": 0.1})
    assert set(r.groups) == {1, "a"}


def test_errors():
    with pytest.raises(ValidationError, match="exactly one"):
        validate_subgroups([1], groups=["a"], requirements={"sensitivity": 0.9})
    with pytest.raises(ValidationError, match="threshold"):
        validate_subgroups([1], scores=[0.1], groups=["a"], requirements={"sensitivity": 0.9})
    with pytest.raises(ValidationError, match="only used"):
        validate_subgroups([1], [1], threshold=0.1, groups=["a"], requirements={"sensitivity": 0.9})
    with pytest.raises(ValidationError, match="same length"):
        validate_subgroups([1, 0], [1, 0], groups=["a"], requirements={"sensitivity": 0.9})
    with pytest.raises(ValidationError, match="one-dimensional"):
        validate_subgroups([1], [1], groups=[["a"]], requirements={"sensitivity": 0.9})
