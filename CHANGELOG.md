# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-04

### Added

- `acceptance_test` and `minimum_trials`: exact one-sided binomial tests
  with Clopper-Pearson bounds and the exact zero-failure sample size.
- `ConfusionCounts`, `validate` and `validate_counts`: local validation
  against requirements on sensitivity, specificity, predictive values and
  accuracy, decided by an intersection-union test.
- `validate_subgroups`, `age_bands` and `adjust_pvalues`: subgroup
  validation with Holm or Bonferroni adjustment of per-subgroup claims.
- `sample_size`, `exact_power`, `detectable_value`, `enrolment_size` and
  `plan_study`: exact planning that accounts for the sawtooth power of
  discrete tests and for random enrolment.
- `calibrate_threshold` and `calibrate_threshold_by_group`: thresholds with
  finite-sample guarantees on sensitivity and specificity, overall and in
  every subgroup at once.
- `build_report` and `StudyInfo`: Markdown and JSON reports organized by
  STARD-AI and TRIPOD+AI topics.
- `simulate_scores`, `simulate_cohort` and `true_rates` for simulation.
- `bedside` command line interface with `sample-size`, `plan`, `accept`,
  `threshold` and `validate`.

[Unreleased]: https://github.com/yunusimanov/bedside/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/yunusimanov/bedside/releases/tag/v0.1.0
