"""Interleaved complex field ops (legacy cmlt / cdiv / conjmlt / spconj / complex)."""

from __future__ import annotations

from typing import Any

import numpy as np

from boreal.stat.rdiag._mojo import _core


def _as_f64(a: Any) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


def multiply(a: Any, b: Any) -> np.ndarray:
    """Interleaved complex multiply (legacy: cmlt)."""
    return np.asarray(_core.complex_multiply(_as_f64(a), _as_f64(b)))


def divide(a: Any, b: Any) -> np.ndarray:
    """Interleaved complex divide; zero denom → 0 (legacy: cdiv)."""
    return np.asarray(_core.complex_divide(_as_f64(a), _as_f64(b)))


def conj_multiply(a: Any, b: Any) -> np.ndarray:
    """``a * conj(b)`` interleaved (legacy: conjmlt)."""
    return np.asarray(_core.complex_conj_multiply(_as_f64(a), _as_f64(b)))


def conjugate(a: Any) -> np.ndarray:
    """Negate imaginary parts (legacy: spconj)."""
    return np.asarray(_core.complex_conjugate(_as_f64(a)))


def modulus(a: Any) -> np.ndarray:
    """``|z|`` in real slot, imag → 0 (legacy: modulus on complex)."""
    return np.asarray(_core.complex_modulus(_as_f64(a)))


def pack(real: Any, imag: Any) -> np.ndarray:
    """Interleave real/imag (legacy: complex join)."""
    return np.asarray(_core.complex_pack(_as_f64(real), _as_f64(imag)))


def unpack(packed: Any) -> tuple[np.ndarray, np.ndarray]:
    """Split interleaved packed array into ``(real, imag)``."""
    stacked = np.asarray(_core.complex_unpack(_as_f64(packed)))
    return stacked[0], stacked[1]
