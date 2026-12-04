from __future__ import annotations

import json
import math

import numpy as np
import pytest

from bedside import METRICS, ConfusionCounts, validate, validate_counts
from bedside.exceptions import ValidationError


def test_counts_and_proportions():
    c = ConfusionCounts.from_predictions([1, 1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 1, 0])
    assert c.to_dict() == {"tp": 2, "fn": 1, "tn": 3, "fp": 1}
    assert c.n == 7
    assert c.prevalence == pytest.approx(3 / 7)
    assert c.counts("accuracy") == (5, 7)
    assert c.counts("npv") == (3, 4)
    assert c.proportion("ppv") == pytest.approx(2 / 3)
    assert math.isnan(ConfusionCounts(0, 0, 0, 0).prevalence)
    assert math.isnan(ConfusionCounts(0, 0, 3, 0).proportion("sensitivity"))
    for m in METRICS:
        assert ConfusionCounts.describe(m)
    with pytest.raises(ValidationError):
        c.counts("auc")
    with pytest.raises(ValidationError):
        ConfusionCounts.describe("auc")
    with pytest.raises(ValidationError):
        ConfusionCounts(-1, 0, 0, 0)


def test_from_scores_uses_greater_or_equal():
    c = ConfusionCounts.from_scores([1, 1, 0, 0], [0.5, 0.4, 0.5, 0.1], 0.5)
    assert (c.tp, c.fn, c.tn, c.fp) == (1, 1, 1, 1)


def test_validate_decisions():
    y = [1] * 60 + [0] * 140
    pred = [1] * 59 + [0] + [0] * 120 + [1] * 20
    ok = validate(y, pred, requirements={"sensitivity": 0.9, "specificity": 0.75})
    assert ok.accepted
    assert ok.status == "accepted"
    bad = validate(y, pred, requirements={"sensitivity": 0.99})
    assert bad.status == "insufficient"
    rejected = validate(y, pred, requirements={"specificity": 0.84})
    assert rejected.status == "rejected"
    assert set(ok.estimates) == set(METRICS)
    assert "decision: ACCEPTED" in ok.summary()
    json.dumps(ok.to_dict())


def test_validate_with_scores():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    s = rng.normal(size=500) + 2.0 * y
    r = validate(y, scores=s, threshold=1.0, requirements={"sensitivity": 0.5})
    assert r.threshold == 1.0
    assert "threshold: score >= 1 is positive" in r.summary()
    assert r.counts == ConfusionCounts.from_scores(y, s, 1.0)


def test_intersection_union_needs_all():
    counts = ConfusionCounts(tp=181, fn=9, tn=300, fp=160)
    r = validate_counts(counts, {"sensitivity": 0.9, "specificity": 0.8})
    assert r.tests["sensitivity"].passed
    assert not r.tests["specificity"].passed
    assert not r.accepted


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (
            {"y_pred": [1, 0], "scores": [0.1, 0.2], "requirements": {"sensitivity": 0.9}},
            "exactly one",
        ),
        ({"requirements": {"sensitivity": 0.9}}, "exactly one"),
        ({"scores": [0.1, 0.2], "requirements": {"sensitivity": 0.9}}, "threshold"),
        ({"y_pred": [1, 0], "threshold": 0.5, "requirements": {"sensitivity": 0.9}}, "only used"),
        ({"y_pred": [1, 0], "requirements": {}}, "non-empty"),
        ({"y_pred": [1, 0], "requirements": {"auc": 0.9}}, "unknown metric"),
        ({"y_pred": [1, 0, 1], "requirements": {"sensitivity": 0.9}}, "same length"),
        ({"y_pred": [1, 2], "requirements": {"sensitivity": 0.9}}, "only 0 and 1"),
        ({"y_pred": [[1, 0]], "requirements": {"sensitivity": 0.9}}, "one-dimensional"),
        ({"y_pred": ["a", "b"], "requirements": {"sensitivity": 0.9}}, "0 and 1"),
        ({"y_pred": [1.0, float("nan")], "requirements": {"sensitivity": 0.9}}, "missing"),
        (
            {"scores": [0.1, float("inf")], "threshold": 0.0, "requirements": {"sensitivity": 0.9}},
            "finite",
        ),
    ],
)
def test_invalid_inputs(kwargs, message):
    with pytest.raises(ValidationError, match=message):
        validate([1, 0], **kwargs)


def test_boolean_inputs():
    r = validate([True, False], [True, False], requirements={"accuracy": 0.5})
    assert r.counts.to_dict() == {"tp": 1, "fn": 0, "tn": 1, "fp": 0}
