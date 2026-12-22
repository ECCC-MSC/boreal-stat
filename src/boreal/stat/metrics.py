"""Pairwise field metrics with optional Mojo acceleration."""

from __future__ import annotations

import importlib
import logging
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def _bundle_dir() -> Path:
    """Site-packages or ``src/`` holding ``cmc_io_stat_metrics``."""
    here = Path(__file__).resolve()
    names = ("cmc_io_stat_metrics.so", "cmc_io_stat_metrics.mojo")
    for directory in (here.parent, *here.parents):
        if any((directory / name).is_file() for name in names):
            return directory
        sibling = directory / "src"
        if any((sibling / name).is_file() for name in names):
            return sibling
    if len(here.parents) > 2:
        return here.parents[2]
    return here.parent


_SRC = _bundle_dir()
_mojo: Any | None = None
_mojo_failed = False


@dataclass
class PairMetrics:
    n: int
    e_max: float
    e_mean: float
    rmse: float
    rel_rmse: float
    bias: float
    c_cor: float
    wall_ms_ours: float = 0.0
    wall_ms_legacy: float = 0.0
    speedup: float = float("nan")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_mojo() -> Any | None:
    global _mojo, _mojo_failed
    if _mojo is not None or _mojo_failed:
        return _mojo
    src = str(_SRC)
    if src not in sys.path:
        sys.path.insert(0, src)
    try:
        _mojo = importlib.import_module("cmc_io_stat_metrics")
        return _mojo
    except Exception:
        pass
    try:
        import mojo.importer  # noqa: F401

        _mojo = importlib.import_module("cmc_io_stat_metrics")
        return _mojo
    except Exception as exc:
        logger.debug("cmc_io_stat_metrics unavailable: %s", exc)
        _mojo_failed = True
        _mojo = None
        return None


def _pair_metrics_numpy(a: np.ndarray, b: np.ndarray) -> PairMetrics:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    n = min(x.size, y.size)
    x, y = x[:n], y[:n]
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    nfin = int(x.size)
    if nfin == 0:
        return PairMetrics(
            n=0,
            e_max=np.nan,
            e_mean=np.nan,
            rmse=np.nan,
            rel_rmse=np.nan,
            bias=np.nan,
            c_cor=np.nan,
        )
    diff = x - y
    e_max = float(np.max(np.abs(diff)))
    e_mean = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    rms_y = float(np.sqrt(np.mean(y * y)))
    rel_rmse = float(rmse / max(rms_y, 1e-30))
    bias = float(np.mean(diff))
    if np.std(x) == 0.0 or np.std(y) == 0.0:
        c_cor = float("nan")
    else:
        c_cor = float(np.corrcoef(x, y)[0, 1])
    return PairMetrics(
        n=nfin,
        e_max=e_max,
        e_mean=e_mean,
        rmse=rmse,
        rel_rmse=rel_rmse,
        bias=bias,
        c_cor=c_cor,
    )


def _pair_metrics_mojo(a: np.ndarray, b: np.ndarray, mod: Any) -> PairMetrics:
    x = np.ascontiguousarray(np.asarray(a, dtype=np.float32).ravel())
    y = np.ascontiguousarray(np.asarray(b, dtype=np.float32).ravel())
    n = min(x.size, y.size)
    out = np.empty(7, dtype=np.float64)
    mod.pair_metrics_f32_into(x[:n], y[:n], out)
    return PairMetrics(
        n=int(out[0]),
        e_max=float(out[1]),
        e_mean=float(out[2]),
        rmse=float(out[3]),
        rel_rmse=float(out[4]),
        bias=float(out[5]),
        c_cor=float(out[6]),
    )


def pair_metrics(
    ours: np.ndarray,
    legacy: np.ndarray,
    *,
    wall_ms_ours: float = 0.0,
    wall_ms_legacy: float = 0.0,
    prefer_mojo: bool = True,
) -> PairMetrics:
    """Compare two arrays; attach optional wall times / speedup."""
    mod = _load_mojo() if prefer_mojo else None
    if mod is not None and hasattr(mod, "pair_metrics_f32_into"):
        try:
            m = _pair_metrics_mojo(ours, legacy, mod)
        except Exception as exc:
            logger.debug("Mojo pair_metrics failed (%s); NumPy fallback", exc)
            m = _pair_metrics_numpy(ours, legacy)
    else:
        m = _pair_metrics_numpy(ours, legacy)
    m.wall_ms_ours = float(wall_ms_ours)
    m.wall_ms_legacy = float(wall_ms_legacy)
    if wall_ms_ours > 0.0 and wall_ms_legacy > 0.0:
        m.speedup = float(wall_ms_legacy / wall_ms_ours)
    else:
        m.speedup = float("nan")
    return m


def timed_pair(
    ours_fn,
    legacy_fn,
    *,
    prefer_mojo: bool = True,
) -> tuple[Any, Any, PairMetrics]:
    """Run two callables that return arrays; return (ours, legacy, metrics)."""
    t0 = time.perf_counter()
    ours = ours_fn()
    t1 = time.perf_counter()
    legacy = legacy_fn()
    t2 = time.perf_counter()
    m = pair_metrics(
        ours,
        legacy,
        wall_ms_ours=(t1 - t0) * 1e3,
        wall_ms_legacy=(t2 - t1) * 1e3,
        prefer_mojo=prefer_mojo,
    )
    return ours, legacy, m
