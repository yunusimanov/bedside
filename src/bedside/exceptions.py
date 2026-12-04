"""Exception classes raised by bedside."""

from __future__ import annotations

__all__ = ["BedsideError", "InfeasibleError", "ValidationError"]


class BedsideError(Exception):
    """Base class for all errors raised by bedside."""


class ValidationError(BedsideError, ValueError):
    """Raised when an argument or an input array is invalid."""


class InfeasibleError(BedsideError):
    """Raised when a requested guarantee cannot be met with the data at hand.

    For example, a threshold that guarantees 95 % sensitivity with 95 %
    confidence needs at least 59 positive cases; with fewer, even a threshold
    below every observed score cannot provide the guarantee.
    """
