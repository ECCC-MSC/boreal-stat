"""Time-axis aggregates (legacy timavg / inttim / dertim family)."""

from __future__ import annotations

from typing import Any

import numpy as np

from boreal.stat.rdiag._mojo import _core


def _as_f64(a: Any) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


def mean(arr: Any) -> np.ndarray:
    """Mean over time axis 0 (legacy: timavg)."""
    return np.asarray(_core.mean(_as_f64(arr)))


def accumulate(arr: Any) -> np.ndarray:
    """Sum over time axis 0 (legacy: accumul fold)."""
    return np.asarray(_core.accumulate(_as_f64(arr)))


def max(arr: Any) -> np.ndarray:
    """Pointwise max over time axis 0 (legacy: timmax)."""
    return np.asarray(_core.max_time(_as_f64(arr)))


def min(arr: Any) -> np.ndarray:
    """Pointwise min over time axis 0 (legacy: timmin)."""
    return np.asarray(_core.min_time(_as_f64(arr)))


def sum(arr: Any) -> np.ndarray:
    """Folded sum over time axis 0 (not classic inttim — see ``cumsum``)."""
    return np.asarray(_core.sum_time(_as_f64(arr)))


def cumsum(arr: Any) -> np.ndarray:
    """Running sum along time axis 0 (legacy: inttim / timsum)."""
    return np.asarray(_core.cumsum_time(_as_f64(arr)))


def diff(arr: Any) -> np.ndarray:
    """Forward differences of length T-1 (NumPy ``diff`` style)."""
    return np.asarray(_core.diff_time(_as_f64(arr)))


def dertim(arr: Any) -> np.ndarray:
    """Classic dertim: ``out[0]=in[0]``, ``out[t]=in[t]-in[t-1]``."""
    return np.asarray(_core.dertim(_as_f64(arr)))


def deviation(arr: Any, avg: Any | None = None) -> np.ndarray:
    """Time anomalies: arr[t] - avg (legacy: timdev).

    If ``avg`` is omitted, the time mean of ``arr`` is used (AVGA from SERA).
    """
    a = _as_f64(arr)
    if avg is None:
        avg = mean(a)
    return np.asarray(_core.deviation(a, _as_f64(avg)))


def diff_sets(a: Any, b: Any, scale: float = 1.0) -> np.ndarray:
    """Scaled set difference ``scale * (b - a)`` (legacy: diftim kernel).

    Classic DIFTIM selects two timesteps from one file then applies
    ``SIGN*(G2-G1)*CONST`` with ``CONST`` equal to 1 or ``1/Δt``.
    """
    return np.asarray(_core.diff_sets(_as_f64(a), _as_f64(b), float(scale)))


def shift(arr: Any, delt: int = 1, *, circular: bool = True) -> np.ndarray:
    """Shift along time axis 0 (legacy: shiftf).

    Positive ``delt`` moves samples toward the series start. Circular wraps;
    non-circular zero-fills.
    """
    return np.asarray(_core.shift_time(_as_f64(arr), int(delt), bool(circular)))


def fill_constant(shape: tuple[int, ...] | list[int], value: float) -> np.ndarray:
    """Fill an array with a constant timestep value (legacy: timegen mode 1)."""
    return np.asarray(_core.fill_constant(list(shape), float(value)))
