# bedside

[![CI](https://github.com/yunusimanov/bedside/actions/workflows/ci.yml/badge.svg)](https://github.com/yunusimanov/bedside/actions/workflows/ci.yml)
[![Docs](https://github.com/yunusimanov/bedside/actions/workflows/docs.yml/badge.svg)](https://yunusimanov.github.io/bedside)
[![PyPI](https://img.shields.io/pypi/v/bedside?label=PyPI&color=blue&style=flat)](https://pypi.org/project/bedside/)
[![Python](https://img.shields.io/pypi/pyversions/bedside?label=Python&style=flat&cacheSeconds=86400)](https://pypi.org/project/bedside/)
[![License: MPL 2.0](https://img.shields.io/badge/License-MPL_2.0-blue.svg)](LICENSE)

**Exact local validation of clinical AI before it reaches the bedside.**

A clinical AI system that performed well in its development study still has
to be shown to work in the hospital that is about to use it: with local
patients, local equipment and local prevalence. Regulators and professional
bodies increasingly expect such a *local validation* before deployment. The
statistics are deceptively simple, a few proportions from a 2 x 2 table, but
the usual practice has three weak points:

1. **Approximate intervals at small counts.** Local studies often have only
   dozens of positive cases, where normal approximations misstate the error
   rate.
2. **Thresholds tuned on the same data.** Choosing the cut-off at which the
   observed sensitivity equals 90 % gives a true sensitivity below 90 % about
   half of the time.
3. **Averages that hide subgroups.** A model can pass overall and fail in
   older patients.

bedside addresses each one with exact, finite-sample methods:

- **Acceptance tests.** Exact one-sided binomial tests with Clopper-Pearson
  bounds for sensitivity, specificity, predictive values and accuracy, and an
  intersection-union decision across requirements that needs no multiplicity
  correction.
- **Sample size planning.** Exact power that accounts for the sawtooth of
  discrete tests, the "rule of three" minimum, and the number of consecutive
  patients to enrol to reach enough positives and negatives.
- **Thresholds with guarantees.** A cut-off chosen from order statistics so
  that the true sensitivity (or specificity) reaches its target with
  probability at least 95 %, for any score distribution and any sample size.
- **Subgroup guarantees.** Validation by age band, sex or site with
  multiplicity control, and a common threshold that keeps its guarantee in
  every subgroup at once.
- **Reporting.** Markdown and JSON reports organized by the STARD-AI and
  TRIPOD+AI topics, marking which items bedside filled and which remain for
  the authors.

bedside is the pre-deployment counterpart of
[anywatch](https://github.com/yunusimanov/anywatch), which monitors the same
systems after deployment.

## Installation

```bash
pip install bedside
```

Python 3.10 or newer is required. The only runtime dependency is NumPy.

## Quick start

### 1. Plan the study

```python
import bedside as bs

plan = bs.plan_study(
    {"sensitivity": (0.95, 0.85), "specificity": (0.90, 0.80)},  # (expected, minimum)
    prevalence=0.2,
)
print(plan.summary())
# sensitivity: n = 85 trials (first size with enough power: 76); pass with at least 78 successes ...
# specificity: n = 124 trials (first size with enough power: 112); pass with at least 107 successes ...
# enrol 479 consecutive patients (prevalence 0.2) to reach these counts with probability 0.9; ...
```

### 2. Choose the threshold on calibration data, with a guarantee

```python
from bedside.datasets import simulate_cohort

cohort = simulate_cohort(6000, prevalence=0.2, auc=0.92, elderly_auc=0.80, seed=7)
cal, val = slice(0, 3000), slice(3000, None)

threshold = bs.calibrate_threshold(cohort.y_true[cal], cohort.scores[cal], sensitivity=0.85)
print(threshold.summary())
# threshold: score >= 0.704359 is positive
# guaranteed sensitivity >= 0.85 with probability >= 0.95 (order statistic 73 of 579; ...)
# naive threshold matching the targets on the same data: 0.797729 (no guarantee)
```

The naive threshold would have been higher and, on new patients, would
deliver less than 85 % sensitivity about half of the time.

### 3. Validate on separate data, overall and by age

```python
result = bs.validate_subgroups(
    cohort.y_true[val],
    scores=cohort.scores[val],
    threshold=threshold.threshold,
    groups=bs.age_bands(cohort.age[val]),
    requirements={"sensitivity": 0.80, "specificity": 0.60},
)
print(result.summary())
#          group      n sensitivity  lower   adj p specificity  lower   adj p
#        overall   3000     517/606  0.827  0.0004   1828/2394  0.749  0.0000
#          18-39    904     159/174  0.870  0.0001     567/730  0.750  0.0000
#          40-64    951     177/191  0.888  0.0000     561/760  0.711  0.0000
#          65-79    558      90/100  0.836  0.0114     350/458  0.729  0.0000
#            80+    587      91/141  0.574  1.0000     350/446  0.750  0.0000
# accepted in every subgroup: False ...
```

The system passes overall, but its sensitivity in patients aged 80 and over
is 57 %: exactly the kind of result an overall analysis hides.

### 4. Write the report

```python
report = bs.build_report(
    result,
    study=bs.StudyInfo(title="Local validation of a sepsis alert", enrolled=6000),
    plan=plan,
    threshold=threshold,
    guideline="stard-ai",
)
report.save("validation_report.md")
```

## What is inside

| Module | Purpose | Main objects |
| --- | --- | --- |
| `bedside.validation` | Exact acceptance tests and subgroup validation | `acceptance_test`, `validate`, `validate_subgroups`, `ConfusionCounts`, `age_bands` |
| `bedside.planning` | Exact sample size and enrolment planning | `sample_size`, `plan_study`, `exact_power`, `enrolment_size`, `detectable_value` |
| `bedside.thresholds` | Thresholds with finite-sample guarantees | `calibrate_threshold`, `calibrate_threshold_by_group` |
| `bedside.reporting` | STARD-AI and TRIPOD+AI oriented reports | `build_report`, `StudyInfo`, `Report` |
| `bedside.datasets` | Simulated cohorts with known truth | `simulate_scores`, `simulate_cohort`, `true_rates` |

## Command line

```bash
bedside plan --sensitivity 0.95 0.85 --specificity 0.9 0.8 --prevalence 0.2
bedside accept --successes 179 --trials 190 --target 0.9
bedside threshold calibration.csv --sensitivity 0.9 --group age_band
bedside validate validation.csv --threshold 0.70 --sensitivity 0.8 --report report.md
```

CSV files need a header with `label` (0 or 1) and `score` columns.

## Documentation

The user guide, the statistical theory and the API reference are at
<https://yunusimanov.github.io/bedside>.

## Related work

bedside is the fourth library in a series on statistically sound use of AI
systems, together with [anywatch](https://github.com/yunusimanov/anywatch)
(post-market monitoring), [fewlabels](https://github.com/yunusimanov/fewlabels)
(prediction-powered inference) and [veracle](https://github.com/yunusimanov/veracle)
(LLM judge evaluation).

## Citing

If you use bedside in academic work, please cite it using the metadata in
[CITATION.cff](CITATION.cff) or the "Cite this repository" button on GitHub.

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) and
the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

bedside is distributed under the [Mozilla Public License 2.0](LICENSE).

## Disclaimer

bedside provides statistical methods. It is not a medical device and does
not replace clinical, regulatory or ethical review of a deployment decision.

## Author

**Yunus Imanov**, Researcher, Department of Engineering Mathematics and
Artificial Intelligence, Azerbaijan Technical University, Baku, Azerbaijan.
Contact: yunus.imanov.fz@student.aztu.edu.az
