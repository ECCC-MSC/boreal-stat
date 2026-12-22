"""Mojo ``cmcstat_kernels`` bridge with a NumPy fallback for Dataset-facing ops."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from boreal.stat._mojo.loader import available, kernels

logger = logging.getLogger(__name__)


class _NumpyCore:
    """Minimal NumPy stand-in for cmcstat_kernels (ke / reductions / basic arith)."""

    @staticmethod
    def _f64(a: Any) -> np.ndarray:
        return np.ascontiguousarray(a, dtype=np.float64)

    def kinetic_energy(self, u: Any, v: Any) -> np.ndarray:
        uu, vv = self._f64(u), self._f64(v)
        if uu.shape != vv.shape:
            raise ValueError("array size mismatch")
        return 0.5 * (uu * uu + vv * vv)

    def add(self, a: Any, b: Any) -> np.ndarray:
        return self._f64(a) + self._f64(b)

    def subtract(self, a: Any, b: Any) -> np.ndarray:
        return self._f64(a) - self._f64(b)

    def multiply(self, a: Any, b: Any) -> np.ndarray:
        return self._f64(a) * self._f64(b)

    def divide(self, a: Any, b: Any) -> np.ndarray:
        aa, bb = self._f64(a), self._f64(b)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.divide(aa, bb)
        out = np.where(bb == 0.0, 0.0, out)
        return out

    def square(self, a: Any) -> np.ndarray:
        aa = self._f64(a)
        return aa * aa

    def modulus(self, a: Any) -> np.ndarray:
        return np.abs(self._f64(a))

    def sqrt(self, a: Any) -> np.ndarray:
        return np.sqrt(self._f64(a))

    def mean(self, a: Any) -> np.ndarray:
        return np.mean(self._f64(a), axis=0)

    def stdev(self, a: Any) -> np.ndarray:
        return np.std(self._f64(a), axis=0, ddof=0)

    def zonal_mean(self, field: Any) -> np.ndarray:
        return np.mean(self._f64(field), axis=-1)

    def zonal_deviation(self, field: Any, zmean: Any) -> np.ndarray:
        f = self._f64(field)
        zm = self._f64(zmean)
        return f - zm[..., np.newaxis]

    def meridional_mean(self, field: Any, weights: Any) -> np.ndarray:
        f = self._f64(field)
        w = self._f64(weights)
        return np.average(f, axis=-2, weights=w)

    def area_mean(self, field: Any, weights: Any) -> np.ndarray:
        """Latitude-weighted surface mean; field ends with (nlat, nlon)."""
        f = self._f64(field)
        wl = self._f64(weights)
        lon_mean = np.mean(f, axis=-1)
        return np.sum(lon_mean * wl * 0.5, axis=-1)

    def global_sum(self, field: Any) -> np.ndarray:
        f = self._f64(field)
        return np.sum(f, axis=(-2, -1))

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(
            f"cmcstat_kernels.{name} requires Mojo (kernels not loaded); NumPy fallback has no '{name}'"
        )


def _load_core() -> Any:
    mod = kernels()
    if mod is not None:
        logger.debug("loaded Mojo cmcstat_kernels")
        return mod
    logger.debug("cmcstat_kernels unavailable; using NumPy fallback")
    return _NumpyCore()


_core: Any = _load_core()

__all__ = ["_core", "available", "kernels"]
