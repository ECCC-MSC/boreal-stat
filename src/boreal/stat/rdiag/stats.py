"""Time statistics / record reductions (legacy timcov / stdev / rmax)."""

from __future__ import annotations

from typing import Any

import numpy as np

from boreal.stat.rdiag._mojo import _core


def _as_f64(a: Any) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


def stdev(arr: Any) -> np.ndarray:
    """Population stdev over time axis 0 (legacy: stdev)."""
    return np.asarray(_core.stdev(_as_f64(arr)))


def variance(arr: Any) -> np.ndarray:
    """Population variance over time axis 0."""
    return np.asarray(_core.variance(_as_f64(arr)))


def covariance(a: Any, b: Any) -> np.ndarray:
    """Population covariance over time axis 0 (legacy: timcov)."""
    return np.asarray(_core.covariance(_as_f64(a), _as_f64(b)))


def record_max(arr: Any) -> np.ndarray:
    """Per-leading-record maximum (legacy: rmax)."""
    return np.asarray(_core.record_max(_as_f64(arr)))


def record_min(arr: Any) -> np.ndarray:
    """Per-leading-record minimum (legacy: rmin)."""
    return np.asarray(_core.record_min(_as_f64(arr)))


def vertical_max(arr: Any) -> np.ndarray:
    """Max over leading (level) axis (legacy: vminmax MAX)."""
    return np.asarray(_core.vertical_max(_as_f64(arr)))


def vertical_min(arr: Any) -> np.ndarray:
    """Min over leading (level) axis (legacy: vminmax MIN)."""
    return np.asarray(_core.vertical_min(_as_f64(arr)))


def area_mean(field: Any, weights: Any) -> np.ndarray:
    """Latitude-weighted surface mean (legacy: globavg).

    ``field`` ends with ``(nlat, nlon)``; ``weights`` length ``nlat`` (classic WL).
    """
    return np.asarray(_core.area_mean(_as_f64(field), _as_f64(weights)))


def global_sum(field: Any) -> np.ndarray:
    """Sum all values per leading slab (legacy: globavg -def)."""
    return np.asarray(_core.global_sum(_as_f64(field)))


def map_scale_factors(nlat: int, nlon: int, kind: str = "gaussian") -> np.ndarray:
    """Latitude weights ``WL`` for ``area_mean`` / MSFACT (legacy: msfact).

    Parameters
    ----------
    kind :
        ``"gaussian"`` — NumPy ``leggauss`` mirrored to ``nlat`` (even);
        ``"uniform"`` — arithmetic mean weights ``WL[j] = 2/nlat``;
        ``"def"`` — classic ``-def`` weights ``WL[j] = 2*nlon`` (sum mode).
    """
    if nlat < 1 or nlon < 1:
        raise ValueError("nlat and nlon must be positive")
    if kind == "uniform":
        return np.full(nlat, 2.0 / float(nlat), dtype=np.float64)
    if kind == "def":
        return np.full(nlat, 2.0 * float(nlon), dtype=np.float64)
    if kind == "gaussian":
        if nlat % 2 != 0:
            raise ValueError("gaussian map_scale_factors needs even nlat")
        from numpy.polynomial.legendre import leggauss

        # Full-globe Gauss–Legendre on [-1, 1]; weights sum to 2 (matches GAUSSG+TRIGL2 scale).
        _x, w = leggauss(nlat)
        return np.asarray(w, dtype=np.float64)
    raise ValueError(f"unknown map_scale_factors kind: {kind!r}")


def globavg(field: Any, weights: Any | None = None, *, def_sum: bool = False) -> np.ndarray:
    """Surface area mean or ``-def`` sum (legacy: globavg).

    If ``def_sum`` is True, returns ``global_sum``. Otherwise uses ``weights``
    (default: Gaussian ``map_scale_factors`` when nlat even, else uniform).
    """
    f = _as_f64(field)
    if def_sum:
        return global_sum(f)
    if f.ndim < 2:
        raise ValueError("globavg field needs (..., nlat, nlon)")
    nlat, nlon = int(f.shape[-2]), int(f.shape[-1])
    if weights is None:
        kind = "gaussian" if nlat % 2 == 0 else "uniform"
        weights = map_scale_factors(nlat, nlon, kind=kind)
    return area_mean(f, weights)
