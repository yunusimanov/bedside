from __future__ import annotations

import json

import pytest

from bedside import (
    ConfusionCounts,
    StudyInfo,
    build_report,
    calibrate_threshold,
    calibrate_threshold_by_group,
    plan_study,
    sample_size,
    validate_counts,
    validate_subgroups,
)
from bedside.datasets import simulate_cohort
from bedside.exceptions import ValidationError


@pytest.fixture
def full():
    cohort = simulate_cohort(6000, prevalence=0.25, seed=11)
    cal_part = cohort.age < 1000  # every case; slicing below splits by index
    idx = cal_part.nonzero()[0]
    cal, val = idx[:3000], idx[3000:]
    threshold = calibrate_threshold(cohort.y_true[cal], cohort.scores[cal], sensitivity=0.85)
    groups = (cohort.age >= 65).astype(int)
    sub = validate_subgroups(
        cohort.y_true[val],
        scores=cohort.scores[val],
        threshold=threshold.threshold,
        groups=groups[val],
        requirements={"sensitivity": 0.8, "specificity": 0.5},
    )
    plan = plan_study({"sensitivity": (0.9, 0.8)}, prevalence=0.25)
    study = StudyInfo(
        title="Local validation of a sepsis alert",
        index_test="SepsisNet 2.1",
        intended_use="Triage support in the emergency department",
        setting="Two hospitals, 2026",
        eligibility="Adults presenting to the emergency department",
        reference_standard="Sepsis-3 criteria adjudicated by two clinicians",
        threshold_rationale="Pre-specified from a calibration sample of 3000 visits.",
        eligible=6500,
        enrolled=6100,
        excluded=100,
        missing_index=40,
        missing_reference=60,
        missing_data_handling="Complete case analysis.",
    )
    return sub, threshold, plan, study


def test_markdown_contains_all_sections(full):
    sub, threshold, plan, study = full
    report = build_report(sub, study=study, plan=plan, threshold=threshold)
    md = report.to_markdown()
    for heading in (
        "Study",
        "Statistical methods",
        "Sample size",
        "Threshold",
        "Participants",
        "2 x 2 table",
        "Accuracy",
        "Requirements",
        "Subgroups",
        "Checklist coverage",
    ):
        assert f"## {heading}" in md
    assert md.startswith("# Local validation of a sepsis alert")
    assert "Clopper-Pearson" in md
    assert "| Enrolled | 6100 |" in md
    assert "Complete case analysis." in md
    statuses = {e.topic: e.status for e in report.checklist}
    assert statuses["Participant flow"] == "reported"
    assert statuses["Intended sample size and how it was determined"] == "reported"
    assert statuses["Limitations, generalizability and implications for practice"] == "authors"


def test_minimal_report_marks_missing_topics():
    result = validate_counts(ConfusionCounts(181, 9, 400, 60), {"sensitivity": 0.9})
    report = build_report(result)
    statuses = {e.topic: e.status for e in report.checklist}
    assert statuses["Intended sample size and how it was determined"] == "authors"
    assert statuses["Participant flow"] == "partial"
    assert report.title == "Local validation report"
    assert "## Study" not in report.to_markdown()


def test_tripod_adds_topics(full):
    sub, _, _, study = full
    stard = build_report(sub, study=study)
    tripod = build_report(sub, study=study, guideline="tripod+ai")
    assert len(tripod.checklist) == len(stard.checklist) + 3
    topics = {e.topic for e in tripod.checklist}
    assert "Fairness assessment approach" in topics
    assert "TRIPOD+AI" in tripod.to_markdown()


def test_json_and_save(full, tmp_path):
    sub, _, _, study = full
    groups = calibrate_threshold_by_group(
        [1] * 100 + [0] * 100, list(range(200)), ["a", "b"] * 100, sensitivity=0.8
    )
    report = build_report(sub, study=study, plan=sample_size(0.95, 0.85), threshold=groups)
    data = json.loads(report.to_json())
    assert data["guideline"] == "stard-ai"
    assert "plan" in data["results"]
    assert "threshold" in data["results"]
    report.save(tmp_path / "r.md")
    report.save(tmp_path / "r.json")
    assert (tmp_path / "r.md").read_text().startswith("# ")
    json.loads((tmp_path / "r.json").read_text())
    with pytest.raises(ValidationError):
        report.save(tmp_path / "r.txt")


def test_insufficient_and_empty_measures():
    result = validate_counts(ConfusionCounts(10, 0, 0, 0), {"sensitivity": 0.9})
    md = build_report(result).to_markdown()
    assert "could not have been demonstrated" in md
    assert "| Specificity | n/a | n/a | 0/0 |" in md
    rejected = validate_counts(ConfusionCounts(150, 40, 100, 0), {"sensitivity": 0.9})
    assert "was not demonstrated" in build_report(rejected).to_markdown()


def test_errors():
    result = validate_counts(ConfusionCounts(181, 9, 400, 60), {"sensitivity": 0.9})
    with pytest.raises(ValidationError, match="guideline"):
        build_report(result, guideline="consort")  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="ValidationResult"):
        build_report("result")  # type: ignore[arg-type]
