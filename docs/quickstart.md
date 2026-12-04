# Quick start

## Test one requirement

52 of 55 patients with the condition were flagged. Is the sensitivity above
85 %?

```python
import bedside as bs

test = bs.acceptance_test(52, 55, target=0.85, metric="sensitivity")
print(test.summary())
# sensitivity: 52/55 = 0.945 (95% CI 0.849 to 0.989); one-sided 95% lower bound 0.865
# vs target 0.85; p = 0.02639; PASS
```

## Validate a model at a fixed threshold

```python
from bedside.datasets import simulate_scores

y, scores = simulate_scores(1000, prevalence=0.3, auc=0.9, seed=4)
result = bs.validate(
    y,
    scores=scores,
    threshold=0.32,
    requirements={"sensitivity": 0.85, "specificity": 0.55},
)
print(result.summary())
```

All requirements must pass for the result to be accepted. This
intersection-union rule controls the error of the overall decision at
`alpha` without any correction.

## Calibrate a threshold with a guarantee

```python
cal = bs.calibrate_threshold(y, scores, sensitivity=0.9)
print(cal.summary())
# threshold: score >= 0.320983 is positive
# guaranteed sensitivity >= 0.9 with probability >= 0.95 (order statistic 22 of 300; ...)
# on the calibration data: sensitivity 0.930, specificity 0.621
# naive threshold matching the targets on the same data: 0.568536 (no guarantee)
```

Use the calibrated threshold on *new* data for the validation; testing a
threshold on the data that chose it is optimistic.

## Plan a study

```python
plan = bs.plan_study({"sensitivity": (0.95, 0.85), "specificity": (0.90, 0.80)}, prevalence=0.2)
print(plan.summary())
```

## Write a report

```python
report = bs.build_report(result, study=bs.StudyInfo(title="Local validation"))
print(report.to_markdown())
```
