"""r.diag-style diagnostics on boreal.io open_fst Datasets.

Public aliases (``ke``, ``globavg``, …) accept ndarray / DataArray / Dataset /
``list[Dataset]``. Low-level array kernels live in ``arith``, ``grid``, ``stats``, …
"""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr

from boreal.stat.rdiag import arith, complex_ops, grid, matrix, spectral, stats, time, zx
from boreal.stat.rdiag._compat import LEGACY_ALIASES
from boreal.stat.rdiag._dataset import (
    as_dataset_list,
    find_by_nomvar,
    physical_data_vars,
    rewrap,
    unwrap_singleton,
    values_f64,
)
from boreal.stat.rdiag._grid import area_weights, horizontal_dims

__all__ = [
    "LEGACY_ALIASES",
    "arith",
    "complex_ops",
    "globavg",
    "grid",
    "ke",
    "kef",
    "laslon",
    "levrev",
    "matrix",
    "meriavg",
    "spectral",
    "stats",
    "stdev",
    "timavg",
    "time",
    "timmax",
    "timmin",
    "transpose",
    "zonavg",
    "zx",
]


def _time_dim(obj: xr.DataArray | xr.Dataset) -> str | None:
    for cand in ("time", "time_counter", "forecast_period", "t"):
        if cand in obj.dims:
            return cand
    return None


def _map_cubes(obj: Any, fn):
    """Apply ``fn`` to each Dataset; unwrap singleton lists."""
    cubes = as_dataset_list(unwrap_singleton(obj) if not isinstance(obj, list) else obj)
    if isinstance(obj, list) and len(obj) != 1:
        return [fn(ds) for ds in cubes]
    if isinstance(obj, list) and len(obj) == 1:
        return fn(cubes[0])
    if isinstance(obj, xr.Dataset):
        return fn(obj)
    # DataArray / ndarray handled by caller
    return fn(cubes[0])


def ke(obj: Any, *, u: str = "UU", v: str = "VV") -> Any:
    """Kinetic energy ``0.5*(U²+V²)`` (legacy: ``ke`` / ``kef``).

    Parameters
    ----------
    obj :
        ``xr.Dataset``, ``list[Dataset]`` from ``open_fst``, two DataArrays,
        or ``(u, v)`` arrays.
    u, v :
        ``fst_nomvar`` codes for wind components (default UU / VV).
    """
    if isinstance(obj, (tuple, list)) and len(obj) == 2 and not isinstance(obj[0], xr.Dataset):
        ua, va = obj
        if isinstance(ua, xr.DataArray) and isinstance(va, xr.DataArray):
            out = arith.kinetic_energy(values_f64(ua), values_f64(va))
            return rewrap(
                out,
                ua,
                name="KE",
                attrs={"fst_nomvar": "KE", "nomvar": "KE", "long_name": "kinetic energy", "units": "m2 s-2"},
            )
        return arith.kinetic_energy(ua, va)

    if isinstance(obj, xr.DataArray):
        raise TypeError("ke(DataArray) needs a Dataset with UU+VV, or pass (u, v)")

    def _one(ds: xr.Dataset) -> xr.DataArray:
        uu = find_by_nomvar(ds, u)
        vv = find_by_nomvar(ds, v)
        uu, vv = xr.align(uu, vv, join="exact")
        out = arith.kinetic_energy(values_f64(uu), values_f64(vv))
        return rewrap(
            out,
            uu,
            name="KE",
            attrs={
                "fst_nomvar": "KE",
                "nomvar": "KE",
                "long_name": "kinetic energy",
                "units": "m2 s-2",
            },
        )

    return _map_cubes(obj, _one)


kef = ke


def zonavg(obj: Any) -> Any:
    """Zonal mean over longitude (legacy: ``zonavg``)."""
    if isinstance(obj, np.ndarray):
        return grid.zonal_mean(obj)
    if isinstance(obj, xr.DataArray):
        ydim, xdim = horizontal_dims(obj)
        if obj.dims[-1] != xdim:
            obj = obj.transpose(..., ydim, xdim)
        out = grid.zonal_mean(values_f64(obj))
        return rewrap(out, obj, drop_dims=(xdim,), name=obj.name)

    def _one(ds: xr.Dataset) -> xr.Dataset:
        ydim, xdim = horizontal_dims(ds)
        data = {}
        for name in physical_data_vars(ds):
            da = ds[name]
            if xdim not in da.dims:
                continue
            arr = da.transpose(..., ydim, xdim) if da.dims[-2:] != (ydim, xdim) else da
            out = grid.zonal_mean(values_f64(arr))
            data[name] = rewrap(out, arr, drop_dims=(xdim,), name=name)
        return xr.Dataset(data, attrs=dict(ds.attrs))

    return _map_cubes(obj, _one)


def meriavg(obj: Any, weights: Any | None = None) -> Any:
    """Meridional mean over latitude (legacy: ``meriavg``)."""
    if isinstance(obj, np.ndarray):
        return grid.meridional_mean(obj, weights)
    if isinstance(obj, xr.DataArray):
        ydim, xdim = horizontal_dims(obj)
        if obj.dims[-2:] != (ydim, xdim):
            obj = obj.transpose(..., ydim, xdim)
        out = grid.meridional_mean(values_f64(obj), weights)
        return rewrap(out, obj, drop_dims=(ydim,), name=obj.name)

    def _one(ds: xr.Dataset) -> xr.Dataset:
        ydim, xdim = horizontal_dims(ds)
        data = {}
        for name in physical_data_vars(ds):
            da = ds[name]
            if ydim not in da.dims:
                continue
            arr = da.transpose(..., ydim, xdim) if da.dims[-2:] != (ydim, xdim) else da
            out = grid.meridional_mean(values_f64(arr), weights)
            data[name] = rewrap(out, arr, drop_dims=(ydim,), name=name)
        return xr.Dataset(data, attrs=dict(ds.attrs))

    return _map_cubes(obj, _one)


def globavg(obj: Any, *, def_sum: bool = False) -> Any:
    """Area-weighted global mean (legacy: ``globavg``).

    On Datasets, prefers CF ``areacell`` / ``areacell_yy``. Arrays without weights
    use Gaussian / uniform latitude weights via ``stats.globavg``.
    """
    if isinstance(obj, np.ndarray):
        return stats.globavg(obj, def_sum=def_sum)

    if isinstance(obj, xr.DataArray):
        # Need parent Dataset for areacell — fall back to lat weights
        ydim, xdim = horizontal_dims(obj)
        if obj.dims[-2:] != (ydim, xdim):
            obj = obj.transpose(..., ydim, xdim)
        if def_sum:
            out = stats.global_sum(values_f64(obj))
        else:
            out = stats.globavg(values_f64(obj))
        return rewrap(out, obj, drop_dims=(ydim, xdim), name=obj.name)

    def _one(ds: xr.Dataset) -> xr.Dataset:
        ydim, xdim = horizontal_dims(ds)
        w = area_weights(ds)
        data = {}
        for name in physical_data_vars(ds):
            da = ds[name]
            if ydim not in da.dims or xdim not in da.dims:
                continue
            if def_sum:
                out = da.sum(dim=(ydim, xdim), skipna=True)
            elif w is not None:
                out = da.weighted(w).mean(dim=(ydim, xdim), skipna=True)
            else:
                # Classic latitude-weight path on trailing (nlat, nlon)
                arr = da.transpose(..., ydim, xdim)
                out_np = stats.globavg(values_f64(arr), def_sum=False)
                out = rewrap(out_np, arr, drop_dims=(ydim, xdim), name=name)
                data[name] = out
                continue
            out = out.copy()
            out.name = name
            out.attrs = dict(da.attrs)
            data[name] = out
        return xr.Dataset(data, attrs=dict(ds.attrs))

    return _map_cubes(obj, _one)


def timavg(obj: Any) -> Any:
    """Mean over the leading/time axis (legacy: ``timavg``)."""
    if isinstance(obj, np.ndarray):
        return time.mean(obj)
    if isinstance(obj, xr.DataArray):
        tdim = _time_dim(obj)
        if tdim is None:
            out = time.mean(values_f64(obj))
            return rewrap(out, obj, drop_dims=(obj.dims[0],), name=obj.name)
        arr = obj.transpose(tdim, ...)
        out = time.mean(values_f64(arr))
        return rewrap(out, arr, drop_dims=(tdim,), name=obj.name)

    def _one(ds: xr.Dataset) -> xr.Dataset:
        data = {name: timavg(ds[name]) for name in physical_data_vars(ds)}
        return xr.Dataset(data, attrs=dict(ds.attrs))

    return _map_cubes(obj, _one)


def timmax(obj: Any) -> Any:
    """Pointwise max over time (legacy: ``timmax``)."""
    if isinstance(obj, np.ndarray):
        return time.max(obj)
    if isinstance(obj, xr.DataArray):
        tdim = _time_dim(obj)
        if tdim is None:
            out = time.max(values_f64(obj))
            return rewrap(out, obj, drop_dims=(obj.dims[0],), name=obj.name)
        arr = obj.transpose(tdim, ...)
        out = time.max(values_f64(arr))
        return rewrap(out, arr, drop_dims=(tdim,), name=obj.name)

    def _one(ds: xr.Dataset) -> xr.Dataset:
        data = {name: timmax(ds[name]) for name in physical_data_vars(ds)}
        return xr.Dataset(data, attrs=dict(ds.attrs))

    return _map_cubes(obj, _one)


def timmin(obj: Any) -> Any:
    """Pointwise min over time (legacy: ``timmin``)."""
    if isinstance(obj, np.ndarray):
        return time.min(obj)
    if isinstance(obj, xr.DataArray):
        tdim = _time_dim(obj)
        if tdim is None:
            out = time.min(values_f64(obj))
            return rewrap(out, obj, drop_dims=(obj.dims[0],), name=obj.name)
        arr = obj.transpose(tdim, ...)
        out = time.min(values_f64(arr))
        return rewrap(out, arr, drop_dims=(tdim,), name=obj.name)

    def _one(ds: xr.Dataset) -> xr.Dataset:
        data = {name: timmin(ds[name]) for name in physical_data_vars(ds)}
        return xr.Dataset(data, attrs=dict(ds.attrs))

    return _map_cubes(obj, _one)


def stdev(obj: Any) -> Any:
    """Population stdev over time (legacy: ``stdev``)."""
    if isinstance(obj, np.ndarray):
        return stats.stdev(obj)
    if isinstance(obj, xr.DataArray):
        tdim = _time_dim(obj)
        if tdim is None:
            out = stats.stdev(values_f64(obj))
            return rewrap(out, obj, drop_dims=(obj.dims[0],), name=obj.name)
        arr = obj.transpose(tdim, ...)
        out = stats.stdev(values_f64(arr))
        return rewrap(out, arr, drop_dims=(tdim,), name=obj.name)

    def _one(ds: xr.Dataset) -> xr.Dataset:
        data = {name: stdev(ds[name]) for name in physical_data_vars(ds)}
        return xr.Dataset(data, attrs=dict(ds.attrs))

    return _map_cubes(obj, _one)


def laslon(obj: Any, *, kind: int = 0) -> Any:
    """Add or remove the repeating last longitude (legacy: ``laslon``).

    ``kind=0`` removes the last lon column; ``kind=1`` duplicates the first
    column onto the end.
    """
    fn = grid.laslon_remove if int(kind) == 0 else grid.laslon_add
    if isinstance(obj, np.ndarray):
        return fn(obj)
    if isinstance(obj, xr.DataArray):
        ydim, xdim = horizontal_dims(obj)
        arr = obj.transpose(..., ydim, xdim) if obj.dims[-2:] != (ydim, xdim) else obj
        out = fn(values_f64(arr))
        if int(kind) == 0:
            new_lon = arr.coords[xdim].values[:-1] if xdim in arr.coords else np.arange(out.shape[-1])
            coords = {k: v for k, v in arr.coords.items() if k != xdim}
            coords[xdim] = (xdim, new_lon)
            return xr.DataArray(out, dims=arr.dims, coords=coords, attrs=dict(arr.attrs), name=arr.name)
        new_lon = (
            np.concatenate([arr.coords[xdim].values, arr.coords[xdim].values[:1]])
            if xdim in arr.coords
            else np.arange(out.shape[-1])
        )
        coords = {k: v for k, v in arr.coords.items() if k != xdim}
        coords[xdim] = (xdim, new_lon)
        return xr.DataArray(out, dims=arr.dims, coords=coords, attrs=dict(arr.attrs), name=arr.name)

    def _one(ds: xr.Dataset) -> xr.Dataset:
        data = {name: laslon(ds[name], kind=kind) for name in physical_data_vars(ds)}
        return xr.Dataset(data, attrs=dict(ds.attrs))

    return _map_cubes(obj, _one)


def levrev(obj: Any) -> Any:
    """Reverse the leading/level axis (legacy: ``levrev``)."""
    if isinstance(obj, np.ndarray):
        return grid.reverse_levels(obj)
    if isinstance(obj, xr.DataArray):
        out = grid.reverse_levels(values_f64(obj))
        return rewrap(out, obj, name=obj.name)

    def _one(ds: xr.Dataset) -> xr.Dataset:
        data = {name: levrev(ds[name]) for name in physical_data_vars(ds)}
        return xr.Dataset(data, attrs=dict(ds.attrs))

    return _map_cubes(obj, _one)


def transpose(obj: Any) -> Any:
    """Swap trailing lat/lon axes (legacy: ``transpos``)."""
    if isinstance(obj, np.ndarray):
        return grid.transpose_latlon(obj)
    if isinstance(obj, xr.DataArray):
        ydim, xdim = horizontal_dims(obj)
        arr = obj.transpose(..., ydim, xdim) if obj.dims[-2:] != (ydim, xdim) else obj
        out = grid.transpose_latlon(values_f64(arr))
        new_dims = (*(d for d in arr.dims if d not in (ydim, xdim)), xdim, ydim)
        return xr.DataArray(out, dims=new_dims, coords=dict(arr.coords), attrs=dict(arr.attrs), name=arr.name)

    def _one(ds: xr.Dataset) -> xr.Dataset:
        data = {name: transpose(ds[name]) for name in physical_data_vars(ds)}
        return xr.Dataset(data, attrs=dict(ds.attrs))

    return _map_cubes(obj, _one)
