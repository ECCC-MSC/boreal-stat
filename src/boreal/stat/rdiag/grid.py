"""Grid-axis reductions, masks, and geometry (legacy zonavg / slice / miroir)."""

from __future__ import annotations

from typing import Any

import numpy as np

from boreal.stat.rdiag._mojo import _core

_OP_CODES = {"EQ": 0, "NE": 1, "LT": 2, "LE": 3, "GT": 4, "GE": 5}


def _as_f64(a: Any) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


def _as_lat_lon(field: Any) -> np.ndarray:
    """Ensure trailing dims are ``(nlat, nlon)``.

    Accepts ``(nlat, nlon)`` or ``(nlon, nlat)`` when square is impossible to
    disambiguate — callers should pass already-oriented arrays for non-square
    grids. Prefer ``(nlat, nlon)`` (xarray style).
    """
    return _as_f64(field)


def zonal_mean(field: Any) -> np.ndarray:
    """Mean over longitude (last axis) (legacy: zonavg)."""
    return np.asarray(_core.zonal_mean(_as_lat_lon(field)))


def zonal_deviation(field: Any, zmean: Any | None = None) -> np.ndarray:
    """Deviations from zonal mean (legacy: zondev)."""
    f = _as_lat_lon(field)
    if zmean is None:
        zmean = zonal_mean(f)
    return np.asarray(_core.zonal_deviation(f, _as_f64(zmean)))


def zonal_variance(field: Any) -> np.ndarray:
    """Population variance over longitude (legacy: zonvar)."""
    return np.asarray(_core.zonal_variance(_as_lat_lon(field)))


def zonal_covariance(a: Any, b: Any) -> np.ndarray:
    """Population covariance over longitude (legacy: zoncov)."""
    return np.asarray(_core.zonal_covariance(_as_lat_lon(a), _as_lat_lon(b)))


def meridional_mean(field: Any, weights: Any | None = None) -> np.ndarray:
    """Weighted mean over latitude (second-to-last axis) (legacy: meriavg kernel).

    Default weights are uniform (arithmetic mean). Classic Gaussian ``meriavg``
    uses map-scale ``WL`` without always normalizing the same way — pass
    explicit weights when matching Fortran listings.
    """
    f = _as_lat_lon(field)
    nlat = int(f.shape[-2])
    if weights is None:
        weights = np.ones(nlat, dtype=np.float64)
    return np.asarray(_core.meridional_mean(f, _as_f64(weights)))


def fmask(field: Any, op: str = "GT", value: float = 0.0) -> np.ndarray:
    """0/1 mask where ``field.op.value`` (legacy: fmask)."""
    code = _OP_CODES.get(op.upper())
    if code is None:
        raise ValueError(f"unknown fmask op {op!r}; use {sorted(_OP_CODES)}")
    return np.asarray(_core.fmask(_as_f64(field), int(code), float(value)))


def rgopr(field: Any, pressures_hpa: Any) -> np.ndarray:
    """``field * Rgas / (p_hPa * 100)`` per level (legacy: rgopr, Rgas=287)."""
    return np.asarray(_core.rgopr(_as_f64(field), _as_f64(pressures_hpa)))


def pressure_increments(pressures_hpa: Any, *, def_bounds: bool = False) -> np.ndarray:
    """Δp in Pa for vertical integrals (legacy: vertinc kernel)."""
    return np.asarray(_core.pressure_increments(_as_f64(pressures_hpa), int(def_bounds)))


def slice_column(field: Any, icol: int) -> np.ndarray:
    """Extract one longitude column; ``icol`` 0-based (legacy: slice KCR=0)."""
    return np.asarray(_core.slice_column(_as_lat_lon(field), int(icol)))


def slice_row(field: Any, irow: int) -> np.ndarray:
    """Extract one latitude row; ``irow`` 0-based (legacy: slice KCR=1)."""
    return np.asarray(_core.slice_row(_as_lat_lon(field), int(irow)))


def laslon_remove(field: Any) -> np.ndarray:
    """Drop last longitude (legacy: laslon KIND=0)."""
    return np.asarray(_core.laslon_remove(_as_lat_lon(field)))


def laslon_add(field: Any) -> np.ndarray:
    """Append first longitude as last (legacy: laslon KIND=1)."""
    return np.asarray(_core.laslon_add(_as_lat_lon(field)))


def window_keep(field: Any, i0: int, i1: int, j0: int, j1: int) -> np.ndarray:
    """Zero outside inclusive lon/lat window (legacy: extrac index form)."""
    return np.asarray(_core.window_keep(_as_lat_lon(field), int(i0), int(i1), int(j0), int(j1)))


def window_expand(
    field: Any,
    out_nlat: int,
    out_nlon: int,
    i0: int = 0,
    j0: int = 0,
    fill: float = 0.0,
) -> np.ndarray:
    """Place a window into a larger lat/lon grid (legacy: windowf expand)."""
    return np.asarray(
        _core.window_expand(
            _as_lat_lon(field),
            int(out_nlat),
            int(out_nlon),
            int(i0),
            int(j0),
            float(fill),
        )
    )


def sign_field(field: Any) -> np.ndarray:
    """Map to −1 / 0 / +1 (numeric kernel of legacy ggsign)."""
    return np.asarray(_core.sign_field(_as_f64(field)))


def coriolis_parameter(lat_rad: Any) -> np.ndarray:
    """``f = 2Ω sin(φ)`` with ``2Ω = π/21600`` (legacy: corpar)."""
    return np.asarray(_core.coriolis_parameter(_as_f64(lat_rad)))


def coriolis_field(lat_rad: Any, nlon: int) -> np.ndarray:
    """Broadcast Coriolis parameter across longitude → ``(nlat, nlon)``."""
    return np.asarray(_core.coriolis_field(_as_f64(lat_rad), int(nlon)))


def mirror_hemisphere(hemi: Any, *, hem: int = 2, sign: float = 1.0) -> np.ndarray:
    """Reflect hemisphere to global (legacy: miroir; no mksymm tropical blend)."""
    return np.asarray(_core.mirror_hemisphere(_as_lat_lon(hemi), int(hem), float(sign)))


def transpose_latlon(field: Any) -> np.ndarray:
    """Swap trailing lat/lon (legacy: transpos)."""
    return np.asarray(_core.transpose_latlon(_as_lat_lon(field)))


def rzonal_mean(field: Any, weight: Any) -> np.ndarray:
    """``Z(w·x)/Z(w)`` over longitude (legacy: rzonavg)."""
    return np.asarray(_core.rzonal_mean(_as_lat_lon(field), _as_lat_lon(weight)))


def vertical_pressure_integral(field: Any, pressures_hpa: Any, *, def_bounds: bool = False) -> np.ndarray:
    """``∫ x dp / g`` with ``g=9.80616`` (legacy: vpint). Leading axis = levels."""
    return np.asarray(_core.vertical_pressure_integral(_as_f64(field), _as_f64(pressures_hpa), int(def_bounds)))


def dxdp(field: Any, pressures: Any, *, kind: int = 0) -> np.ndarray:
    """``∂x/∂p`` (legacy: dxdp). Leading axis = levels; ``kind`` 0=centered."""
    return np.asarray(_core.dxdp(_as_f64(field), _as_f64(pressures), int(kind)))


def vertical_pressure_integral_levels(field: Any, pressures_hpa: Any, *, def_bounds: bool = False) -> np.ndarray:
    """Cumulative ``∫ x dp/g`` per level (legacy: vpintl). Same shape as input."""
    return np.asarray(_core.vertical_pressure_integral_levels(_as_f64(field), _as_f64(pressures_hpa), int(def_bounds)))


def split_hemispheres(field: Any) -> tuple[np.ndarray, np.ndarray]:
    """Split global grid into (first_half, second_half) (legacy: gghems).

    For classic IG2≠1 row order this is (SH, NH). Even ``nlat`` required.
    """
    stacked = np.asarray(_core.split_hemispheres(_as_lat_lon(field)))
    return stacked[0], stacked[1]


def make_symmetric(hemi: Any, *, hem: int = 2) -> np.ndarray:
    """Symmetric global from hemisphere (legacy: mksymm)."""
    return np.asarray(_core.make_symmetric(_as_lat_lon(hemi), int(hem)))


def make_antisymmetric(hemi: Any, *, hem: int = 2) -> np.ndarray:
    """Anti-symmetric global from hemisphere (legacy: mkunsy)."""
    return np.asarray(_core.make_antisymmetric(_as_lat_lon(hemi), int(hem)))


def smooth_grid(field: Any, *, geom: float = 0.0, normalize: bool = False, periodic: bool = True) -> np.ndarray:
    """Geographical smoother (legacy: smooth). ``periodic=False`` for SUBA."""
    return np.asarray(
        _core.smooth_grid(
            _as_lat_lon(field),
            float(geom),
            int(bool(normalize)),
            int(bool(periodic)),
        )
    )


_GGTRIG_KIND = {"COS": 0, "SIN": 1, "TAN": 2, "IDF": 3}


def ggtrig_lat(
    field: Any,
    lat_rad: Any,
    *,
    kind: str = "COS",
    power: int = 1,
    const: float = 1.0,
) -> np.ndarray:
    """``field * const * trig(lat)^n`` (legacy: ggtrig LON=0)."""
    code = _GGTRIG_KIND.get(kind.upper())
    if code is None:
        raise ValueError(f"unknown ggtrig kind {kind!r}; use {sorted(_GGTRIG_KIND)}")
    return np.asarray(_core.ggtrig_lat(_as_lat_lon(field), _as_f64(lat_rad), int(code), int(power), float(const)))


def pressure_fill(pressures_hpa: Any, spatial: int) -> np.ndarray:
    """Broadcast pressures to ``(nlev, spatial)`` (legacy: pgen PRES)."""
    return np.asarray(_core.pressure_fill(_as_f64(pressures_hpa), int(spatial)))


def dlat_centered(field: Any, dlat_rad: float) -> np.ndarray:
    """Latitude derivative with uniform ``Δφ`` (legacy: ggdlat simple path)."""
    return np.asarray(_core.dlat_centered(_as_lat_lon(field), float(dlat_rad)))


def dlon_centered(field: Any, dlon_rad: float) -> np.ndarray:
    """Periodic longitude derivative with uniform ``Δλ`` (legacy: ggdlon simple)."""
    return np.asarray(_core.dlon_centered(_as_lat_lon(field), float(dlon_rad)))


def reverse_levels(field: Any) -> np.ndarray:
    """Reverse leading level axis (legacy: levrev)."""
    return np.asarray(_core.reverse_levels(_as_f64(field)))


def pressure_half_levels(pr: Any) -> np.ndarray:
    """Half-level pressures from full levels (legacy: beta PH setup)."""
    return np.asarray(_core.pressure_half_levels(_as_f64(pr)))


def pressure_beta(ps: Any, pr: Any) -> np.ndarray:
    """β(ps, level) for increasing pressure (legacy: beta)."""
    return np.asarray(_core.pressure_beta(_as_f64(ps), _as_f64(pr)))


def pressure_delhat(ps: Any, pr: Any) -> np.ndarray:
    """δ̂ step function vs full levels (legacy: delhat)."""
    return np.asarray(_core.pressure_delhat(_as_f64(ps), _as_f64(pr)))


def flat_boundary(
    field: Any,
    *,
    n_west: int = 3,
    n_east: int = 3,
    n_south: int = 3,
    n_north: int = 3,
) -> np.ndarray:
    """Flatten lateral boundaries (legacy: flat; NBG/NBD/NBB/NBH)."""
    return np.asarray(
        _core.flat_boundary(
            _as_lat_lon(field),
            int(n_west),
            int(n_east),
            int(n_south),
            int(n_north),
        )
    )


def oilfill(
    field: Any,
    mask: Any,
    *,
    radius: int = 1,
    periodic_lon: bool = False,
) -> np.ndarray:
    """Fill holes from neighbors (legacy: oilfill). ``mask`` 1=valid, 0=hole."""
    return np.asarray(
        _core.oilfill(
            _as_lat_lon(field),
            _as_f64(mask),
            int(radius),
            bool(periodic_lon),
        )
    )
