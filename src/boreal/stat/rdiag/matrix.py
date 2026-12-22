"""Matrix and series kernels (legacy mmult / mtrace / lagcor family)."""

from __future__ import annotations

from typing import Any

import numpy as np

from boreal.stat.rdiag._mojo import _core


def _as_f64(a: Any) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


def multiply(a: Any, b: Any) -> np.ndarray:
    """``A @ B`` (legacy: mmult)."""
    return np.asarray(_core.matrix_multiply(_as_f64(a), _as_f64(b)))


def multiply_transpose(a: Any, b: Any) -> np.ndarray:
    """``A.T @ B`` (legacy: tmmult)."""
    return np.asarray(_core.matrix_multiply_transpose(_as_f64(a), _as_f64(b)))


def trace(a: Any) -> float:
    """Matrix trace (legacy: mtrace)."""
    return float(np.asarray(_core.matrix_trace(_as_f64(a))))


def invert(a: Any) -> np.ndarray:
    """Dense inverse (legacy: minvers)."""
    return np.asarray(_core.matrix_invert(_as_f64(a)))


def lag_correlation(a: Any, b: Any, lag: int = 0) -> float:
    """Pearson correlation at lag (legacy: lagcor kernel)."""
    return float(np.asarray(_core.lag_correlation(_as_f64(a), _as_f64(b), int(lag))))


def record_correlation(a: Any, b: Any) -> float:
    """Pearson correlation of two records (legacy: fullcor pair)."""
    return float(np.asarray(_core.record_correlation(_as_f64(a), _as_f64(b))))
