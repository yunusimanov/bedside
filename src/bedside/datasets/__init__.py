"""Synthetic data with known operating characteristics."""

from bedside.datasets.synthetic import (
    Cohort,
    binormal_separation,
    simulate_cohort,
    simulate_scores,
    true_rates,
)

__all__ = ["Cohort", "binormal_separation", "simulate_cohort", "simulate_scores", "true_rates"]
