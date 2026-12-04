"""Exact local validation of a binary index test."""

from bedside.validation.acceptance import AcceptanceTest, acceptance_test, minimum_trials
from bedside.validation.confusion import METRICS, ConfusionCounts
from bedside.validation.local import ValidationResult, validate, validate_counts
from bedside.validation.subgroups import (
    SubgroupValidation,
    adjust_pvalues,
    age_bands,
    validate_subgroups,
)

__all__ = [
    "METRICS",
    "AcceptanceTest",
    "ConfusionCounts",
    "SubgroupValidation",
    "ValidationResult",
    "acceptance_test",
    "adjust_pvalues",
    "age_bands",
    "minimum_trials",
    "validate",
    "validate_counts",
    "validate_subgroups",
]
