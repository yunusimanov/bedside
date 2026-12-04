"""bedside: exact local validation and threshold selection for clinical AI."""

from bedside._version import __version__
from bedside.planning import (
    SampleSizePlan,
    StudyPlan,
    detectable_value,
    enrolment_size,
    exact_power,
    plan_study,
    sample_size,
)
from bedside.reporting import ChecklistEntry, Report, StudyInfo, build_report
from bedside.thresholds import (
    GroupThresholds,
    Guarantee,
    ThresholdCalibration,
    calibrate_threshold,
    calibrate_threshold_by_group,
)
from bedside.validation import (
    METRICS,
    AcceptanceTest,
    ConfusionCounts,
    SubgroupValidation,
    ValidationResult,
    acceptance_test,
    adjust_pvalues,
    age_bands,
    minimum_trials,
    validate,
    validate_counts,
    validate_subgroups,
)

__all__ = [
    "METRICS",
    "AcceptanceTest",
    "ChecklistEntry",
    "ConfusionCounts",
    "GroupThresholds",
    "Guarantee",
    "Report",
    "SampleSizePlan",
    "StudyInfo",
    "StudyPlan",
    "SubgroupValidation",
    "ThresholdCalibration",
    "ValidationResult",
    "__version__",
    "acceptance_test",
    "adjust_pvalues",
    "age_bands",
    "build_report",
    "calibrate_threshold",
    "calibrate_threshold_by_group",
    "detectable_value",
    "enrolment_size",
    "exact_power",
    "minimum_trials",
    "plan_study",
    "sample_size",
    "validate",
    "validate_counts",
    "validate_subgroups",
]
