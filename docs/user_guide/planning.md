# Planning the study

## Sample size for one requirement

`sample_size(expected, target)` finds the number of trials (positives for
sensitivity, negatives for specificity) for which the exact test passes with
the requested power when the true value is `expected`.

```python
plan = bs.sample_size(0.95, 0.85, power=0.8)
plan.n_first, plan.n, plan.critical_value
# (59, 68, 63)
```

## The sawtooth

The power of an exact test is not monotone in \(n\). The critical number of
successes moves in integer steps, and between steps the power drops:

| n | 60 | 61 | 62 | 63 | 64 | 65 | 66 | 67 | 68 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| power | 0.820 | 0.811 | 0.802 | 0.793 | 0.784 | 0.775 | 0.766 | 0.757 | 0.876 |

Planning with the first adequate size (59 here) is fragile: if a few more
positives are enrolled than planned, the power falls below 80 %. bedside
therefore reports the *robust* size, the smallest \(n\) from which every
larger size reaches the goal (68 here), checked up to a horizon well beyond
the answer.

## Fixed data sets

For a retrospective study with a fixed number of cases, `detectable_value`
gives the smallest true value that can be demonstrated with the requested
power:

```python
bs.detectable_value(80, 0.85)  # 0.94
```

## Consecutive enrolment

With consecutive enrolment the number of positives is random. Enrolling
`n_cases / prevalence` patients falls short about half of the time.
`enrolment_size` returns the number of patients that reaches the required
positives with a chosen assurance:

```python
bs.enrolment_size(85, 0.2), bs.enrolment_size(85, 0.2, assurance=0.5)
# (479, 424)
```

`plan_study` combines everything. All requirements must pass, and positives
and negatives are independent, so each requirement is planned at power
\(\text{power}^{1/k}\) for \(k\) requirements. The enrolment then reaches all
trial counts at once with the chosen assurance, computed exactly from the
binomial distribution of the number of positives.

```python
plan = bs.plan_study({"sensitivity": (0.95, 0.85), "specificity": (0.90, 0.80)}, prevalence=0.2)
print(plan.summary())
# sensitivity: n = 85 trials ...
# specificity: n = 124 trials ...
# enrol 479 consecutive patients (prevalence 0.2) to reach these counts with probability 0.9; ...
```
