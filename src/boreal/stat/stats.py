"""Field and pair statistics kernels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from boreal.stat.metrics import pair_metrics
from boreal.stat.rdiag._dataset import physical_data_vars, values_f64


@dataclass
class FieldStats:
    min: float
    max: float
    mean: float
    stdev: float
    imin: int
    jmin: int
    imax: int
    jmax: int
    count: int


@dataclass
class PairStats:
    e_max: float
    e_mean: float
    e_rms: float
    bias: float
    c_cor: float
    n: int
    rel_rmse: float = float("nan")


def field_stats(arr: Any, mask: np.ndarray | None = None) -> FieldStats | dict[str, FieldStats]:
    """Min/max/mean/stdev for an array or per physical var of a Dataset."""
    try:
        import xarray as xr
    except ImportError:
        xr = None  # type: ignore

    if xr is not None and isinstance(arr, xr.Dataset):
        return {name: field_stats(values_f64(arr[name]), mask) for name in physical_data_vars(arr)}
    if xr is not None and isinstance(arr, xr.DataArray):
        arr = values_f64(arr)

    a = np.asarray(arr, dtype=np.float64)
    if mask is not None:
        a = np.where(mask, np.nan, a)
    flat = a.ravel()
    valid = flat[np.isfinite(flat)]
    if valid.size == 0:
        return FieldStats(np.nan, np.nan, np.nan, np.nan, -1, -1, -1, -1, 0)
    amin = float(np.nanmin(a))
    amax = float(np.nanmax(a))
    ijmin = np.unravel_index(np.nanargmin(a), a.shape)
    ijmax = np.unravel_index(np.nanargmax(a), a.shape)
    return FieldStats(
        min=amin,
        max=amax,
        mean=float(np.nanmean(a)),
        stdev=float(np.nanstd(a)),
        imin=int(ijmin[0]) if a.ndim >= 1 else 0,
        jmin=int(ijmin[1]) if a.ndim >= 2 else 0,
        imax=int(ijmax[0]) if a.ndim >= 1 else 0,
        jmax=int(ijmax[1]) if a.ndim >= 2 else 0,
        count=int(valid.size),
    )


def pair_stats(
    a: np.ndarray,
    b: np.ndarray,
    mask: np.ndarray | None = None,
) -> PairStats:
    """Thin adapter over ``pair_metrics`` (Mojo when available)."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask).astype(bool)
        x = np.where(m, np.nan, x)
        y = np.where(m, np.nan, y)
    pm = pair_metrics(x, y)
    return PairStats(
        e_max=pm.e_max,
        e_mean=pm.e_mean,
        e_rms=pm.rmse,
        bias=pm.bias,
        c_cor=pm.c_cor,
        n=pm.n,
        rel_rmse=pm.rel_rmse,
    )


def fststats(path: str) -> list[FieldStats]:
    """Classic fststats face — one FieldStats per data record via boreal.io."""
    try:
        from boreal.io.fst import read_record, scan
    except ImportError as exc:
        raise ImportError(
            "fststats requires boreal.io; install boreal-stat[boreal.io] or open with "
            "boreal.io.open_fst and call boreal.stat.field_stats(ds)"
        ) from exc

    idx = scan(path, decode="keys")
    out: list[FieldStats] = []
    for i, row in enumerate(idx.rows):
        if row.get("masks"):
            continue
        try:
            rec = read_record(idx, i)
            out.append(field_stats(rec.values))
        except Exception:
            continue
    return out
