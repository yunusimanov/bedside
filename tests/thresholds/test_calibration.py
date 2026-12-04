from __future__ import annotations

import json

import numpy as np
import pytest
from scipy import stats

from bedside import calibrate_threshold, calibrate_threshold_by_group, minimum_trials
from bedside.datasets import simulate_cohort, simulate_scores, true_rates
from bedside.exceptions import InfeasibleError, ValidationError


@pytest.mark.parametrize(
    ("n", "prevalence", "auc", "sens", "spec"),
    [
        (400, 0.25, 0.9, 0.9, None),
        (1500, 0.1, 0.85, 0.95, None),
        (600, 0.3, 0.9, None, 0.85),
        (1500, 0.3, 0.95, 0.8, 0.75),
    ],
)
def test_guarantee_holds_and_naive_does_not(n, prevalence, auc, sens, spec):
    reps = 400
    guaranteed = naive = 0
    for seed in range(reps):
        y, s = simulate_scores(n, prevalence=prevalence, auc=auc, seed=seed)
        cal = calibrate_threshold(y, s, sensitivity=sens, specificity=spec)
        true_sens, true_spec = true_rates(cal.threshold, auc)
        guaranteed += (sens is None or true_sens >= sens) and (spec is None or true_spec >= spec)
        if sens is not None and spec is None:
            naive += true_rates(cal.naive_threshold, auc)[0] >= sens
    # 95% guarantee; allow Monte Carlo error of three standard errors.
    assert guaranteed / reps >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / reps)
    if sens is not None and spec is None:
        assert naive / reps < 0.7


def test_guarantee_with_ties():
    # Heavily tied scores: the order statistic argument stays conservative.
    rng = np.random.default_rng(1)
    fails = 0
    reps = 400
    levels = np.arange(10)
    probs = np.array([1, 1, 2, 3, 5, 8, 13, 21, 34, 55], dtype=float)
    probs /= probs.sum()
    for _ in range(reps):
        pos = rng.choice(levels, size=200, p=probs).astype(float)
        y = np.ones(200, dtype=int)
        cal = calibrate_threshold(y, pos, sensitivity=0.8)
        true = probs[levels >= cal.threshold].sum()
        fails += true < 0.8
    assert fails / reps <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / reps)


def test_rank_and_bound_formulas():
    y, s = simulate_scores(2000, prevalence=0.25, auc=0.9, seed=1)
    cal = calibrate_threshold(y, s, sensitivity=0.9)
    g = cal.guarantees["sensitivity"]
    assert g.violation_bound == pytest.approx(stats.binom.cdf(g.rank - 1, g.n, 0.1))
    assert g.violation_bound <= 0.05 < stats.binom.cdf(g.rank, g.n, 0.1)
    assert cal.threshold == np.sort(s[y == 1])[g.rank - 1]
    assert cal.calibration.proportion("sensitivity") >= 0.9
    spec = calibrate_threshold(y, s, specificity=0.8).guarantees["specificity"]
    assert spec.violation_bound == pytest.approx(stats.binom.sf(spec.rank - 1, spec.n, 0.8))
    json.dumps(cal.to_dict())
    assert "guaranteed sensitivity" in cal.summary()


def test_predict_and_evaluate():
    y, s = simulate_scores(1000, prevalence=0.3, auc=0.9, seed=5)
    cal = calibrate_threshold(y, s, sensitivity=0.85)
    assert cal.predict(s).sum() == int((s >= cal.threshold).sum())
    assert cal.evaluate(y, s) == cal.calibration


def test_optimize_choice():
    y, s = simulate_scores(3000, prevalence=0.3, auc=0.95, seed=2)
    a = calibrate_threshold(y, s, sensitivity=0.85, specificity=0.8, optimize="specificity")
    b = calibrate_threshold(y, s, sensitivity=0.85, specificity=0.8, optimize="sensitivity")
    assert a.threshold == a.guarantees["sensitivity"].limit
    assert b.threshold == b.guarantees["specificity"].limit
    assert b.threshold <= a.threshold
    assert all(q.alpha == 0.025 for q in a.guarantees.values())
    with pytest.raises(ValidationError, match="optimize"):
        calibrate_threshold(y, s, sensitivity=0.85, specificity=0.8, optimize="auc")  # type: ignore[arg-type]


def test_infeasible_cases():
    y = np.array([1] * (minimum_trials(0.95) - 1) + [0] * 100)
    s = np.linspace(0, 1, y.size)
    with pytest.raises(InfeasibleError, match="at least 59 positive"):
        calibrate_threshold(y, s, sensitivity=0.95)
    with pytest.raises(InfeasibleError, match="negative"):
        calibrate_threshold(np.ones(50, dtype=int), np.zeros(50), specificity=0.9)
    y, s = simulate_scores(2000, prevalence=0.5, auc=0.6, seed=0)
    with pytest.raises(InfeasibleError, match="both targets"):
        calibrate_threshold(y, s, sensitivity=0.95, specificity=0.95)
    with pytest.raises(ValidationError, match="target"):
        calibrate_threshold(y, s)


def test_common_threshold_across_groups():
    cohort = simulate_cohort(12000, prevalence=0.3, auc=0.92, elderly_auc=0.8, seed=8)
    groups = np.where(cohort.age >= 65, "65+", "<65")
    result = calibrate_threshold_by_group(cohort.y_true, cohort.scores, groups, sensitivity=0.85)
    assert result.threshold is not None
    limits = [c.guarantees["sensitivity"].limit for c in result.per_group.values()]
    assert result.threshold == min(limits)
    assert result.alpha_per_group == pytest.approx(0.025)
    assert "common threshold" in result.summary()
    separate = calibrate_threshold_by_group(
        cohort.y_true, cohort.scores, groups, sensitivity=0.85, simultaneous=False
    )
    assert separate.alpha_per_group == 0.05
    both = calibrate_threshold_by_group(
        cohort.y_true, cohort.scores, groups, sensitivity=0.8, specificity=0.6
    )
    assert both.threshold is not None


def test_group_infeasibility_is_reported():
    y = np.array([1] * 200 + [0] * 200 + [1] * 5 + [0] * 5)
    s = np.r_[np.linspace(1, 2, 200), np.linspace(0, 1, 200), np.ones(5), np.zeros(5)]
    g = ["big"] * 400 + ["small"] * 10
    result = calibrate_threshold_by_group(y, s, g, sensitivity=0.9)
    assert result.threshold is None
    assert result.infeasible_groups == ["small"]
    assert "infeasible" in result.summary()
    y2, s2 = simulate_scores(4000, prevalence=0.5, auc=0.6, seed=3)
    g2 = np.where(np.arange(4000) % 2, "a", "b")
    clash = calibrate_threshold_by_group(y2, s2, g2, sensitivity=0.9, specificity=0.3)
    if clash.threshold is None:
        assert clash.reason
    mixed = calibrate_threshold_by_group(y2, s2, [1, "x"] * 2000, sensitivity=0.6)
    assert len(mixed.per_group) == 2
    with pytest.raises(ValidationError):
        calibrate_threshold_by_group([], [], [], sensitivity=0.9)


def test_clash_between_group_limits():
    # Group a needs a low threshold for sensitivity, group b a high one for
    # specificity, so no common threshold exists although each group is fine.
    y = np.r_[np.ones(300), np.zeros(300), np.ones(300), np.zeros(300)].astype(int)
    s = np.r_[
        np.linspace(0, 1, 300),
        np.linspace(-2, -1, 300),
        np.linspace(3, 4, 300),
        np.linspace(1.5, 2.5, 300),
    ]
    g = ["a"] * 600 + ["b"] * 600
    result = calibrate_threshold_by_group(y, s, g, sensitivity=0.9, specificity=0.9)
    assert result.threshold is None
    assert "both targets" in result.reason
