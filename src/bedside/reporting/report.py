"""Reports for local validation studies, organized by STARD-AI and TRIPOD+AI topics.

bedside writes the statistical parts of a validation report from the
results it computed: the participant numbers, the 2 x 2 table, exact
estimates with confidence intervals, the acceptance decisions, the threshold
and how it was chosen, subgroup results and the sample size rationale. It
then lists the topics of the chosen reporting guideline and marks each one as
filled by bedside or left for the authors.

The guidelines are:

* STARD-AI (Sounderajah et al., Nature Medicine, 2025), which extends the
  30 items of STARD 2015 with 18 new or modified items for diagnostic
  accuracy studies of AI systems, and
* TRIPOD+AI (Collins et al., BMJ, 2024), the 27 item checklist for studies
  that develop or evaluate clinical prediction models.

The checklist mapping is organized by topic rather than item number. It is a
writing aid and does not replace the official checklists, which should be
consulted and submitted with the manuscript.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any, Literal

from bedside._version import __version__
from bedside.exceptions import ValidationError
from bedside.planning.sample_size import SampleSizePlan, StudyPlan
from bedside.thresholds.calibration import GroupThresholds, ThresholdCalibration
from bedside.validation.confusion import METRICS
from bedside.validation.local import ValidationResult
from bedside.validation.subgroups import SubgroupValidation

__all__ = ["ChecklistEntry", "Report", "StudyInfo", "build_report"]

Guideline = Literal["stard-ai", "tripod+ai"]

_GUIDELINE_NAMES = {
    "stard-ai": "STARD-AI (Sounderajah et al., Nature Medicine 2025)",
    "tripod+ai": "TRIPOD+AI (Collins et al., BMJ 2024)",
}

_LABELS = {
    "sensitivity": "Sensitivity",
    "specificity": "Specificity",
    "ppv": "Positive predictive value",
    "npv": "Negative predictive value",
    "accuracy": "Accuracy",
}


@dataclass(frozen=True)
class StudyInfo:
    """Descriptive information about the study, supplied by the authors.

    All fields are optional. Filled fields appear in the report and mark the
    matching checklist topics as reported.

    Attributes
    ----------
    title : str
        Study title.
    index_test : str
        The AI system, its version and manufacturer or developer.
    intended_use : str
        Clinical role and intended users.
    setting : str
        Sites, care level and recruitment period.
    eligibility : str
        Inclusion and exclusion criteria.
    reference_standard : str
        Reference standard and its rationale.
    threshold_rationale : str
        How the positivity threshold was chosen, and whether it was
        pre-specified.
    eligible, enrolled, excluded : int, optional
        Participant flow counts.
    missing_index, missing_reference : int, optional
        Cases without an index test or reference standard result.
    missing_data_handling : str
        How missing or indeterminate results were handled.
    """

    title: str = ""
    index_test: str = ""
    intended_use: str = ""
    setting: str = ""
    eligibility: str = ""
    reference_standard: str = ""
    threshold_rationale: str = ""
    eligible: int | None = None
    enrolled: int | None = None
    excluded: int | None = None
    missing_index: int | None = None
    missing_reference: int | None = None
    missing_data_handling: str = ""


@dataclass(frozen=True)
class ChecklistEntry:
    """One topic of a reporting guideline.

    Attributes
    ----------
    section : str
        Manuscript section.
    topic : str
        What the guideline asks to report.
    status : {"reported", "partial", "authors"}
        ``"reported"`` when bedside wrote it, ``"partial"`` when bedside
        wrote the statistical part only, ``"authors"`` when it must be
        written by the authors.
    where : str
        The report section that covers it, if any.
    """

    section: str
    topic: str
    status: str
    where: str = ""


@dataclass(frozen=True)
class Report:
    """A validation report with sections and a checklist mapping.

    Use :meth:`to_markdown` for a human readable document,
    :meth:`to_dict` or :meth:`to_json` for machine readable output.
    """

    title: str
    guideline: str
    sections: list[tuple[str, str]]
    checklist: list[ChecklistEntry]
    data: dict[str, Any] = field(repr=False)

    def to_markdown(self) -> str:
        """Return the report as Markdown."""
        parts = [f"# {self.title}", ""]
        for heading, body in self.sections:
            parts += [f"## {heading}", "", body.rstrip(), ""]
        parts += [
            f"## Checklist coverage: {_GUIDELINE_NAMES[self.guideline]}",
            "",
            "Topics are listed by manuscript section. Consult the official checklist "
            "for item numbers and wording.",
            "",
            "| Section | Topic | Status | Where |",
            "| --- | --- | --- | --- |",
        ]
        marks = {"reported": "reported", "partial": "partly reported", "authors": "to complete"}
        for e in self.checklist:
            parts.append(f"| {e.section} | {e.topic} | {marks[e.status]} | {e.where} |")
        parts += ["", f"_Generated by bedside {__version__}._", ""]
        return "\n".join(parts)

    def to_dict(self) -> dict[str, Any]:
        """Return the report as a JSON-serializable dictionary."""
        return {
            "title": self.title,
            "guideline": self.guideline,
            "bedside_version": __version__,
            "sections": [{"heading": h, "markdown": b} for h, b in self.sections],
            "checklist": [asdict(e) for e in self.checklist],
            "results": self.data,
        }

    def to_json(self, indent: int = 2) -> str:
        """Return :meth:`to_dict` as a JSON string."""
        return json.dumps(self.to_dict(), indent=indent, default=float)

    def save(self, path: str | PathLike[str]) -> None:
        """Write Markdown (``.md``) or JSON (``.json``) depending on the suffix."""
        p = Path(path)
        if p.suffix.lower() == ".json":
            p.write_text(self.to_json(), encoding="utf-8")
        elif p.suffix.lower() in (".md", ".markdown"):
            p.write_text(self.to_markdown(), encoding="utf-8")
        else:
            raise ValidationError("the file name must end in .md or .json")


def _pct(x: float) -> str:
    return "n/a" if x != x else f"{100 * x:.1f}%"


def _flow(study: StudyInfo, result: ValidationResult) -> str:
    c = result.counts
    rows = []
    for label, value in (
        ("Eligible", study.eligible),
        ("Enrolled", study.enrolled),
        ("Excluded", study.excluded),
        ("Missing index test result", study.missing_index),
        ("Missing reference standard", study.missing_reference),
    ):
        if value is not None:
            rows.append(f"| {label} | {value} |")
    rows.append(f"| Analysed | {c.n} |")
    rows.append(f"| Reference standard positive | {c.n_positive} ({_pct(c.prevalence)}) |")
    rows.append(f"| Reference standard negative | {c.n_negative} |")
    text = "| Stage | Participants |\n| --- | --- |\n" + "\n".join(rows)
    if study.missing_data_handling:
        text += f"\n\nMissing or indeterminate results: {study.missing_data_handling}"
    return text


def _table(result: ValidationResult) -> str:
    c = result.counts
    return (
        "| Index test | Reference positive | Reference negative | Total |\n"
        "| --- | --- | --- | --- |\n"
        f"| Positive | {c.tp} | {c.fp} | {c.tp + c.fp} |\n"
        f"| Negative | {c.fn} | {c.tn} | {c.fn + c.tn} |\n"
        f"| Total | {c.n_positive} | {c.n_negative} | {c.n} |"
    )


def _accuracy(result: ValidationResult) -> str:
    conf = round(100 * (1 - result.alpha))
    lines = [
        f"| Measure | Estimate | {conf}% CI (Clopper-Pearson) | Count |",
        "| --- | --- | --- | --- |",
    ]
    for m in METRICS:
        t = result.estimates[m]
        if t.trials == 0:
            lines.append(f"| {_LABELS[m]} | n/a | n/a | 0/0 |")
            continue
        lo, hi = t.ci
        lines.append(
            f"| {_LABELS[m]} | {_pct(t.estimate)} | {_pct(lo)} to {_pct(hi)} | "
            f"{t.successes}/{t.trials} |"
        )
    lines.append("")
    lines.append(
        "Predictive values depend on the prevalence in this sample and do not transfer "
        "to settings with a different prevalence."
    )
    return "\n".join(lines)


def _decisions(result: ValidationResult) -> str:
    conf = round(100 * (1 - result.alpha))
    lines = [
        f"| Requirement | Target | One-sided {conf}% lower bound | p-value | Result |",
        "| --- | --- | --- | --- | --- |",
    ]
    for m, t in result.tests.items():
        lines.append(
            f"| {_LABELS[m]} | {_pct(t.target)} | {_pct(t.lower_bound)} | "
            f"{t.p_value:.4g} | {t.status} |"
        )
    verdict = {
        "accepted": "All requirements were demonstrated.",
        "rejected": "At least one requirement was not demonstrated.",
        "insufficient": (
            "At least one requirement could not have been demonstrated even with a perfect "
            "result, because there were too few cases."
        ),
    }[result.status]
    lines += ["", f"Overall decision: **{result.status}**. {verdict}"]
    return "\n".join(lines)


def _methods(result: ValidationResult, has_subgroups: bool, has_threshold: bool) -> str:
    a = result.alpha
    text = [
        "Each performance requirement was tested with an exact one-sided binomial test of "
        f"H0: p <= target at level {a:g}; equivalently, the requirement was met when the "
        f"one-sided {1 - a:.0%} Clopper-Pearson lower confidence bound exceeded the target. "
        "Two-sided intervals are exact Clopper-Pearson intervals at the same level.",
        "The study was accepted only if every requirement was met. This intersection-union "
        "test controls the probability of a wrong acceptance at the nominal level without "
        "multiplicity adjustment (Berger, 1982).",
    ]
    if has_subgroups:
        text.append(
            "Subgroup results are reported with p-values adjusted across subgroups to control "
            "the familywise error rate of the per-subgroup claims."
        )
    if has_threshold:
        text.append(
            "The positivity threshold was chosen from order statistics of calibration scores so "
            "that the true sensitivity or specificity reaches its target with the stated "
            "probability for any score distribution (Neyman-Pearson umbrella construction; "
            "Tong, Feng and Li, 2018). The threshold must be fixed before the validation data "
            "are analysed."
        )
    text.append(f"Analyses used bedside {__version__}.")
    return "\n\n".join(text)


def _threshold_text(cal: ThresholdCalibration | GroupThresholds, study: StudyInfo) -> str:
    lines = []
    if isinstance(cal, GroupThresholds):
        lines.append("```text\n" + cal.summary() + "\n```")
    else:
        lines.append("```text\n" + cal.summary() + "\n```")
    if study.threshold_rationale:
        lines.append(study.threshold_rationale)
    return "\n\n".join(lines)


def _plan_text(plan: StudyPlan | SampleSizePlan) -> str:
    return "```text\n" + plan.summary() + "\n```"


def _subgroup_text(sub: SubgroupValidation) -> str:
    return "```text\n" + sub.summary() + "\n```"


def _entries(
    guideline: Guideline,
    study: StudyInfo,
    *,
    has_plan: bool,
    has_threshold: bool,
    has_subgroups: bool,
) -> list[ChecklistEntry]:
    def by(value: object, where: str) -> tuple[str, str]:
        return ("reported", where) if value else ("authors", "")

    flow_known = study.enrolled is not None or study.eligible is not None
    missing_known = (
        study.missing_index is not None
        or study.missing_reference is not None
        or bool(study.missing_data_handling)
    )
    rows: list[tuple[str, str, tuple[str, str]]] = [
        (
            "Title and abstract",
            "Identification of the study and at least one accuracy measure",
            ("partial", "Results"),
        ),
        (
            "Introduction",
            "Intended use and clinical role of the AI system",
            by(study.intended_use, "Study"),
        ),
        (
            "Methods",
            "Eligibility criteria and setting, locations and dates",
            by(study.eligibility and study.setting, "Study"),
        ),
        (
            "Methods",
            "Index test: AI system, version and development data",
            by(study.index_test, "Study"),
        ),
        ("Methods", "Reference standard and its rationale", by(study.reference_standard, "Study")),
        (
            "Methods",
            "Positivity threshold: definition, rationale, pre-specified or not",
            ("reported", "Threshold") if has_threshold else by(study.threshold_rationale, "Study"),
        ),
        (
            "Methods",
            "Intended sample size and how it was determined",
            ("reported", "Sample size") if has_plan else ("authors", ""),
        ),
        (
            "Methods",
            "Statistical methods for accuracy estimates and uncertainty",
            ("reported", "Statistical methods"),
        ),
        (
            "Methods",
            "Handling of missing or indeterminate results",
            ("reported", "Participants") if missing_known else ("authors", ""),
        ),
        (
            "Methods",
            "Analyses of variability across subgroups and sites",
            ("reported", "Subgroups") if has_subgroups else ("authors", ""),
        ),
        (
            "Results",
            "Participant flow",
            ("reported", "Participants") if flow_known else ("partial", "Participants"),
        ),
        (
            "Results",
            "Cross tabulation of index test by reference standard",
            ("reported", "2 x 2 table"),
        ),
        ("Results", "Estimates of accuracy with confidence intervals", ("reported", "Accuracy")),
        ("Results", "Prevalence in the study sample", ("reported", "Participants")),
        (
            "Results",
            "Performance in key subgroups (including sociodemographic groups)",
            ("reported", "Subgroups") if has_subgroups else ("authors", ""),
        ),
        (
            "Discussion",
            "Limitations, generalizability and implications for practice",
            ("authors", ""),
        ),
        ("Other", "Registration, protocol, funding and conflicts of interest", ("authors", "")),
        (
            "Other",
            "Availability of data, code and the AI system",
            ("partial", "Statistical methods"),
        ),
    ]
    if guideline == "tripod+ai":
        rows[1:1] = [
            (
                "Introduction",
                "Known health inequalities between sociodemographic groups",
                ("authors", ""),
            )
        ]
        rows.insert(
            -3,
            (
                "Results",
                "Model calibration and discrimination (not covered by threshold-based analyses)",
                ("authors", ""),
            ),
        )
        rows.insert(
            -3,
            (
                "Methods",
                "Fairness assessment approach",
                ("reported", "Subgroups") if has_subgroups else ("authors", ""),
            ),
        )
    return [ChecklistEntry(section=s, topic=t, status=st, where=w) for s, t, (st, w) in rows]


def build_report(
    validation: ValidationResult | SubgroupValidation,
    *,
    study: StudyInfo | None = None,
    plan: StudyPlan | SampleSizePlan | None = None,
    threshold: ThresholdCalibration | GroupThresholds | None = None,
    guideline: Guideline = "stard-ai",
) -> Report:
    """Assemble a validation report.

    Parameters
    ----------
    validation : ValidationResult or SubgroupValidation
        The main analysis.
    study : StudyInfo, optional
        Descriptive information written by the authors.
    plan : StudyPlan or SampleSizePlan, optional
        The sample size plan of the study.
    threshold : ThresholdCalibration or GroupThresholds, optional
        How the threshold was calibrated.
    guideline : {"stard-ai", "tripod+ai"}
        Reporting guideline for the checklist mapping.

    Returns
    -------
    Report

    Examples
    --------
    >>> from bedside import ConfusionCounts, validate_counts
    >>> result = validate_counts(ConfusionCounts(181, 9, 400, 60), {"sensitivity": 0.9})
    >>> report = build_report(result, study=StudyInfo(title="Local validation"))
    >>> report.to_markdown().splitlines()[0]
    '# Local validation'
    >>> sum(e.status == "authors" for e in report.checklist) > 0
    True
    """
    if guideline not in _GUIDELINE_NAMES:
        raise ValidationError(
            f"guideline must be one of {tuple(_GUIDELINE_NAMES)}, got {guideline!r}"
        )
    study = study or StudyInfo()
    if isinstance(validation, SubgroupValidation):
        main, subgroups = validation.overall, validation
    elif isinstance(validation, ValidationResult):
        main, subgroups = validation, None
    else:
        raise ValidationError("validation must be a ValidationResult or SubgroupValidation")
    title = study.title or "Local validation report"
    sections: list[tuple[str, str]] = []
    described = [
        (label, value)
        for label, value in (
            ("Index test", study.index_test),
            ("Intended use", study.intended_use),
            ("Setting", study.setting),
            ("Eligibility", study.eligibility),
            ("Reference standard", study.reference_standard),
        )
        if value
    ]
    if described:
        sections.append(("Study", "\n".join(f"- **{k}:** {v}" for k, v in described)))
    sections.append(
        ("Statistical methods", _methods(main, subgroups is not None, threshold is not None))
    )
    if plan is not None:
        sections.append(("Sample size", _plan_text(plan)))
    if threshold is not None:
        sections.append(("Threshold", _threshold_text(threshold, study)))
    sections.append(("Participants", _flow(study, main)))
    sections.append(("2 x 2 table", _table(main)))
    sections.append(("Accuracy", _accuracy(main)))
    sections.append(("Requirements", _decisions(main)))
    if subgroups is not None:
        sections.append(("Subgroups", _subgroup_text(subgroups)))
    data: dict[str, Any] = {"validation": validation.to_dict()}
    if plan is not None:
        data["plan"] = plan.to_dict() if isinstance(plan, StudyPlan) else asdict(plan)
    if isinstance(threshold, ThresholdCalibration):
        data["threshold"] = threshold.to_dict()
    elif isinstance(threshold, GroupThresholds):
        data["threshold"] = {
            "common": threshold.threshold,
            "per_group": {
                str(g): (None if c is None else c.to_dict()) for g, c in threshold.per_group.items()
            },
        }
    checklist = _entries(
        guideline,
        study,
        has_plan=plan is not None,
        has_threshold=threshold is not None,
        has_subgroups=subgroups is not None,
    )
    return Report(
        title=title, guideline=guideline, sections=sections, checklist=checklist, data=data
    )
