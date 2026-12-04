"""Argument and array validation."""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from bedside.exceptions import ValidationError

__all__ = [
    "as_binary",
    "as_groups",
    "as_scores",
    "check_alpha",
    "check_count",
    "check_probability",
    "check_same_length",
]


def check_alpha(alpha: float, name: str = "alpha") -> float:
    """Return ``alpha`` as a float in ``(0, 0.5]`` or raise."""
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValidationError(f"{name} must be a number, got {alpha!r}")
    value = float(alpha)
    if not 0.0 < value <= 0.5:
        raise ValidationError(f"{name} must lie in (0, 0.5], got {value}")
    return value


def check_probability(value: float, name: str) -> float:
    """Return ``value`` as a float strictly between 0 and 1 or raise."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be a number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or not 0.0 < out < 1.0:
        raise ValidationError(f"{name} must lie strictly between 0 and 1, got {value}")
    return out


def check_count(value: int, name: str, minimum: int = 0) -> int:
    """Return ``value`` as an int of at least ``minimum`` or raise."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValidationError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValidationError(f"{name} must be at least {minimum}, got {value}")
    return int(value)


def as_binary(values: ArrayLike, name: str) -> NDArray[np.int_]:
    """Return a one-dimensional array of 0 and 1, accepting booleans."""
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValidationError(f"{name} must be one-dimensional, got shape {arr.shape}")
    if arr.dtype == bool:
        return arr.astype(int)
    if not np.issubdtype(arr.dtype, np.number):
        raise ValidationError(f"{name} must contain 0 and 1 or booleans")
    if np.any(np.isnan(arr.astype(float))):
        raise ValidationError(f"{name} contains missing values; remove or impute them first")
    if not np.all(np.isin(arr, (0, 1))):
        raise ValidationError(f"{name} must contain only 0 and 1")
    return arr.astype(int)


def as_scores(values: ArrayLike, name: str = "scores") -> NDArray[np.float64]:
    """Return a one-dimensional array of finite floats."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValidationError(f"{name} must be one-dimensional, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"{name} must be finite; remove missing or infinite values")
    return arr


def as_groups(values: ArrayLike | Sequence[Hashable], name: str = "groups") -> NDArray[Any]:
    """Return a one-dimensional object array of group labels."""
    arr = np.asarray(values, dtype=object)
    if arr.ndim != 1:
        raise ValidationError(f"{name} must be one-dimensional, got shape {arr.shape}")
    return arr


def check_same_length(**arrays: NDArray[Any]) -> int:
    """Raise unless all arrays have the same length; return that length."""
    lengths = {name: len(a) for name, a in arrays.items()}
    if len(set(lengths.values())) > 1:
        detail = ", ".join(f"{k}={v}" for k, v in lengths.items())
        raise ValidationError(f"inputs must have the same length ({detail})")
    return next(iter(lengths.values()), 0)
