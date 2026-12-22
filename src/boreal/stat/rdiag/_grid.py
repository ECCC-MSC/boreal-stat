"""Horizontal dims and area weights for boreal.io-style Datasets."""

from __future__ import annotations

import xarray as xr

_HORIZ_PAIRS = (
    ("rlat", "rlon"),
    ("lat", "lon"),
    ("y", "x"),
)


def horizontal_dims(ds: xr.Dataset | xr.DataArray) -> tuple[str, str]:
    """Return ``(ydim, xdim)`` matching boreal.io open_fst cubes."""
    dims = ds.dims if isinstance(ds, xr.Dataset) else {d: ds.sizes[d] for d in ds.dims}
    for y, x in _HORIZ_PAIRS:
        if y in dims and x in dims:
            return y, x
    raise ValueError(f"no recognized horizontal dims (rlat/rlon, lat/lon, or y/x) in {list(dims)}")


def area_weights(ds: xr.Dataset) -> xr.DataArray | None:
    """Cell area for weighted stats: ``areacell_yy`` else ``areacell``."""
    if "areacell_yy" in ds:
        return ds["areacell_yy"]
    if "areacell" in ds:
        return ds["areacell"]
    return None


def require_area_weights(ds: xr.Dataset) -> xr.DataArray:
    w = area_weights(ds)
    if w is None:
        raise ValueError(
            "Dataset has no areacell / areacell_yy; "
            "open with boreal.io.open_fst(..., cell_measures=True) "
            "or attach_cell_measures"
        )
    return w
