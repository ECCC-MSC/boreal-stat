"""Field arithmetic (legacy addf / xlin / unary family)."""

from __future__ import annotations

from typing import Any

import numpy as np

from boreal.stat.rdiag._mojo import _core


def _as_f64(a: Any) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


def add(a: Any, b: Any) -> np.ndarray:
    """Elementwise a + b (legacy: add / addf)."""
    return np.asarray(_core.add(_as_f64(a), _as_f64(b)))


def subtract(a: Any, b: Any) -> np.ndarray:
    """Elementwise a - b (legacy: sub / subf)."""
    return np.asarray(_core.subtract(_as_f64(a), _as_f64(b)))


def multiply(a: Any, b: Any) -> np.ndarray:
    """Elementwise a * b (legacy: mlt / mltf)."""
    return np.asarray(_core.multiply(_as_f64(a), _as_f64(b)))


def divide(a: Any, b: Any) -> np.ndarray:
    """Elementwise a / b with x/0 -> 0 (legacy: div / divf)."""
    return np.asarray(_core.divide(_as_f64(a), _as_f64(b)))


def linear(a: Any, scale: float = 1.0, offset: float = 0.0) -> np.ndarray:
    """Y = scale * X + offset (legacy: xlin)."""
    return np.asarray(_core.linear(_as_f64(a), float(scale), float(offset)))


def linear_combine(a: Any, b: Any, ca: float = 1.0, cb: float = 1.0, cc: float = 0.0) -> np.ndarray:
    """Z = ca*X + cb*Y + cc (legacy: xylin)."""
    return np.asarray(_core.linear_combine(_as_f64(a), _as_f64(b), float(ca), float(cb), float(cc)))


def power(a: Any, exp: float) -> np.ndarray:
    """Elementwise a ** exp (legacy: fpow)."""
    return np.asarray(_core.power(_as_f64(a), float(exp)))


def exp(a: Any) -> np.ndarray:
    """Elementwise exp(a) (legacy: expone)."""
    return np.asarray(_core.exp(_as_f64(a)))


def log(a: Any) -> np.ndarray:
    """Elementwise ln(a) (legacy: loge)."""
    return np.asarray(_core.log(_as_f64(a)))


def sqrt(a: Any) -> np.ndarray:
    """Elementwise sqrt(a) (legacy: sqroot)."""
    return np.asarray(_core.sqrt(_as_f64(a)))


def square(a: Any) -> np.ndarray:
    """Elementwise a*a (legacy: square)."""
    return np.asarray(_core.square(_as_f64(a)))


def cos(a: Any) -> np.ndarray:
    """Elementwise cos(a) in radians (legacy: cos / cosf)."""
    return np.asarray(_core.cos(_as_f64(a)))


def sin(a: Any) -> np.ndarray:
    """Elementwise sin(a) in radians (legacy: sin / sinf)."""
    return np.asarray(_core.sin(_as_f64(a)))


def kinetic_energy(u: Any, v: Any) -> np.ndarray:
    """KE = 0.5*(U^2+V^2) (legacy: kef / ke)."""
    return np.asarray(_core.kinetic_energy(_as_f64(u), _as_f64(v)))


def y_to_x(y: Any, x: Any) -> np.ndarray:
    """Z = Y ** X (legacy: ytox)."""
    return np.asarray(_core.y_to_x(_as_f64(y), _as_f64(x)))


def modulus(a: Any) -> np.ndarray:
    """Elementwise |a| for real fields (legacy: modulus)."""
    return np.asarray(_core.modulus(_as_f64(a)))


def ps_multiply(multi: Any, surface: Any) -> np.ndarray:
    """Multiply each level of `multi` by `surface` (legacy: psmlt).

    ``multi`` size must be ``nlev * surface.size`` (level-major C layout).
    """
    return np.asarray(_core.ps_multiply(_as_f64(multi), _as_f64(surface)))


def ps_divide(multi: Any, surface: Any) -> np.ndarray:
    """Divide each level of `multi` by `surface`; x/0 → 0 (legacy: psdiv)."""
    return np.asarray(_core.ps_divide(_as_f64(multi), _as_f64(surface)))


def g_add(x: Any, y: Any) -> np.ndarray:
    """Add Y onto each set of X (legacy: gadd / add2d).

    Same size → elementwise; else ``x.size == nlev * y.size`` broadcasts Y.
    """
    return np.asarray(_core.g_add(_as_f64(x), _as_f64(y)))


def g_multiply(x: Any, y: Any) -> np.ndarray:
    """Multiply each set of X by Y (legacy: gmlt / mlt2d)."""
    return np.asarray(_core.g_multiply(_as_f64(x), _as_f64(y)))


def g_divide(x: Any, y: Any) -> np.ndarray:
    """Divide each set of X by Y; x/0 → 0 (legacy: gdiv)."""
    return np.asarray(_core.g_divide(_as_f64(x), _as_f64(y)))


# Classic fintern / tdpack DELTA and TCDK
_DELTA_VIRT = 0.6077686814144
_TCDK = 273.15


def virtual_temperature(t: Any, q: Any, *, celsius: bool = False) -> np.ndarray:
    """``Tv = T · (1 + Δ·q)`` with ``Δ`` from tdpack (legacy: gptavt).

    Pass ``celsius=True`` for RPN ``TT`` (°C) → ``VT`` (°C) matching classic
    ``gptavt`` on standard files.
    """
    return np.asarray(_core.virtual_temperature(_as_f64(t), _as_f64(q), bool(celsius)))


def temperature_from_virtual(tv: Any, q: Any, *, celsius: bool = False) -> np.ndarray:
    """``T = Tv / (1 + Δ·q)`` (legacy: gpvtat). See ``virtual_temperature``."""
    return np.asarray(_core.temperature_from_virtual(_as_f64(tv), _as_f64(q), bool(celsius)))
