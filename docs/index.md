# bedside

**Exact local validation of clinical AI before it reaches the bedside.**

Before a hospital switches on a clinical AI system, it has to show that the
system works for its own patients. bedside provides the statistics for that
decision, with methods that are exact at the small sample sizes typical of
local studies:

| Question | bedside |
| --- | --- |
| Is sensitivity at least 90 %? | Exact one-sided test with a Clopper-Pearson bound: `acceptance_test`, `validate` |
| How many patients do we need? | Exact power, sawtooth-aware: `sample_size`, `plan_study`, `enrolment_size` |
| Which threshold should we use? | Order statistic threshold with a finite-sample guarantee: `calibrate_threshold` |
| Does it work in older patients too? | Subgroup tests and a common guaranteed threshold: `validate_subgroups`, `calibrate_threshold_by_group` |
| How do we report it? | Markdown and JSON reports mapped to STARD-AI and TRIPOD+AI: `build_report` |

## The workflow

1. **Plan** the number of positive and negative cases and the number of
   patients to enrol.
2. **Calibrate** the threshold on one part of the data, or take the
   manufacturer's pre-specified threshold.
3. **Validate** the fixed threshold on separate data, overall and in
   subgroups.
4. **Report** the results with the reporting guideline in mind.

After deployment, [anywatch](https://github.com/yunusimanov/anywatch)
continues with anytime-valid post-market monitoring.

!!! note
    bedside provides statistical methods. It is not a medical device and
    does not replace clinical, regulatory or ethical review.
