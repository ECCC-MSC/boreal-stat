"""Dataset / DataArray helpers for boreal.io open_fst cubes."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import xarray as xr

_SKIP_NAMES = frozenset(
    {
        "areacell",
        "areacell_yy",
        "yin_yang_mask",
        "crs_latlon",
        "rotated_pole",
        "rotated_pole_yin",
        "rotated_pole_yang",
        "polar_stereo",
    }
)

_SKIP_PREFIXES = ("crs_", "rotated_pole")


def is_physical_var(name: str, da: xr.DataArray | None = None) -> bool:
    if name in _SKIP_NAMES or name.startswith(_SKIP_PREFIXES):
        return False
    return not (da is not None and da.ndim == 0 and "grid_mapping_name" in da.attrs)


def physical_data_vars(ds: xr.Dataset) -> list[str]:
    return [n for n in ds.data_vars if is_physical_var(n, ds[n])]


def fst_nomvar(da: xr.DataArray) -> str:
    nom = da.attrs.get("fst_nomvar") or da.attrs.get("nomvar") or da.name
    return str(nom).strip().upper() if nom is not None else ""


def find_by_nomvar(ds: xr.Dataset, nomvar: str) -> xr.DataArray:
    """Return the DataArray whose ``fst_nomvar`` matches (case-insensitive)."""
    target = nomvar.strip().upper()
    for name in physical_data_vars(ds):
        da = ds[name]
        if fst_nomvar(da) == target:
            return da
    # Fallback: exact data_var name
    if target in ds:
        return ds[target]
    raise KeyError(f"no variable with fst_nomvar={nomvar!r} in {list(ds.data_vars)}")


def as_dataset_list(obj: Any) -> list[xr.Dataset]:
    """Normalize open_fst list / Dataset / DataArray into Dataset list."""
    if isinstance(obj, list):
        if not obj:
            return []
        if all(isinstance(x, xr.Dataset) for x in obj):
            return obj
        raise TypeError("list must contain xarray.Dataset cubes")
    if isinstance(obj, xr.Dataset):
        return [obj]
    if isinstance(obj, xr.DataArray):
        name = obj.name or "var"
        return [obj.to_dataset(name=name)]
    raise TypeError(f"expected Dataset, list[Dataset], or DataArray; got {type(obj)}")


def unwrap_singleton(obj: Any) -> xr.Dataset | list[xr.Dataset]:
    """If ``open_fst`` returned a one-element list, return the Dataset."""
    if isinstance(obj, list) and len(obj) == 1 and isinstance(obj[0], xr.Dataset):
        return obj[0]
    return obj


def values_f64(da: xr.DataArray) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(da.data), dtype=np.float64)


def rewrap(
    data: np.ndarray,
    template: xr.DataArray,
    *,
    name: str | None = None,
    dims: Sequence[str] | None = None,
    attrs: dict[str, Any] | None = None,
    drop_dims: Iterable[str] = (),
) -> xr.DataArray:
    """Build a DataArray from kernel output, preserving coords/attrs."""
    drop = set(drop_dims)
    if dims is None:
        dims = tuple(d for d in template.dims if d not in drop)
    coords = {}
    for d in dims:
        if d in template.coords:
            coords[d] = template.coords[d]
        elif d in template.dims:
            # size-matched coord from template indexes
            pass
    # Non-dim coords that still apply
    for k, v in template.coords.items():
        if k in coords or k in drop:
            continue
        if set(getattr(v, "dims", ())) <= set(dims):
            coords[k] = v
    out_attrs = dict(template.attrs)
    if attrs:
        out_attrs.update(attrs)
    return xr.DataArray(
        data,
        dims=dims,
        coords=coords,
        attrs=out_attrs,
        name=name if name is not None else template.name,
    )
