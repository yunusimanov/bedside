# Reporting

## Guidelines

- **STARD-AI** (Sounderajah et al., *Nature Medicine*, 2025) extends the
  30 items of STARD 2015 with 18 new or modified items for diagnostic
  accuracy studies of AI systems.
- **TRIPOD+AI** (Collins et al., *BMJ*, 2024) is the 27 item checklist for
  studies that develop or evaluate clinical prediction models, whether built
  with regression or machine learning. It replaces TRIPOD 2015.

## What bedside writes

`build_report` assembles the statistical parts of a report:

- statistical methods, written from the analysis that was run;
- sample size rationale, from a `StudyPlan` or `SampleSizePlan`;
- threshold and how it was chosen, from a `ThresholdCalibration`;
- participant flow, 2 x 2 table, prevalence;
- all five accuracy measures with exact intervals;
- requirement decisions with lower bounds and p-values;
- subgroup results.

Descriptive information that only the authors know goes into `StudyInfo`:
the AI system and its version, intended use, setting, eligibility,
reference standard, threshold rationale and participant numbers.

```python
report = bs.build_report(
    result,
    study=bs.StudyInfo(
        title="Local validation of a sepsis alert",
        index_test="SepsisNet 2.1",
        reference_standard="Sepsis-3 criteria adjudicated by two clinicians",
        enrolled=6100,
        excluded=100,
    ),
    plan=plan,
    threshold=cal,
    guideline="stard-ai",
)
report.save("report.md")  # or report.json
```

## Checklist coverage

The report ends with a table of guideline topics, each marked *reported*,
*partly reported* or *to complete*. The mapping is organized by topic, not by
item number: it helps to write a complete report, but the official checklist
should still be filled in and submitted with the manuscript.
