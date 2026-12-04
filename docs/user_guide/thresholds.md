# Thresholds with guarantees

## The problem with the usual threshold

A common recipe picks the threshold at which the *observed* sensitivity on
local data equals the target. The observed sensitivity is an estimate, so
the true sensitivity at that threshold is below the target roughly half of
the time. In simulations with binormal scores, the usual threshold met a
90 % sensitivity target on new patients in only about 41 % of repetitions.

## A threshold with a finite-sample guarantee

bedside chooses the threshold so that

\[
P\big(\text{true sensitivity} \ge \tau\big) \ge 1 - \alpha ,
\]

with the probability taken over the calibration sample. Let \(s_{(1)} \le
\dots \le s_{(n)}\) be the scores of the positive calibration cases and
predict positive when the score is at least \(t = s_{(k)}\). The true miss
rate \(F(t^-)\) is stochastically smaller than the \(k\)-th order statistic of
\(n\) uniforms, so

\[
P\big(\text{sensitivity} < \tau\big) \le P\big(\text{Binomial}(n, 1 - \tau) \le k - 1\big).
\]

bedside takes the largest \(k\) that keeps this at most \(\alpha\). The
argument uses no distributional assumption, is exact at every \(n\) and stays
conservative with tied scores. It is the Neyman-Pearson umbrella algorithm of
Tong, Feng and Li (2018) applied to sensitivity; the same construction on the
negative scores guarantees specificity.

In the same simulations, the guaranteed threshold met the target in 97 % of
repetitions, as promised.

```python
cal = bs.calibrate_threshold(y, scores, sensitivity=0.9)
g = cal.guarantees["sensitivity"]
g.rank, g.n, g.violation_bound
```

## Too few positives

The guarantee needs at least `minimum_trials(target, alpha)` cases of the
relevant class: 59 positives for 95 % sensitivity at 95 % confidence. With
fewer, `calibrate_threshold` raises `InfeasibleError` with the number
needed.

## Both sensitivity and specificity

Every threshold below the sensitivity limit keeps the sensitivity guarantee
and every threshold above the specificity limit keeps the specificity
guarantee. With both targets, each limit uses \(\alpha/2\) and any threshold
between them guarantees both. `optimize="specificity"` (default) takes the
highest such threshold, `optimize="sensitivity"` the lowest. If the limits
cross, no threshold can guarantee both targets with the available data.

## Validate on new data

The calibration guarantee is about the true performance. A separate
validation sample, analysed with `validate`, then provides the formal
acceptance test at that fixed threshold.
