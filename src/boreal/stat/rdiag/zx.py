"""Zonal cross-section kernels (legacy zxdev / zxmav / zxtrig family)."""

from __future__ import annotations

from typing import Any

import numpy as np

from boreal.stat.rdiag._mojo import _core


def _as_f64(a: Any) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


def meridional_mean(field: Any) -> np.ndarray:
    """Mean over latitude → ``(..., nlev)`` (legacy: zxmav, uniform)."""
    return np.asarray(_core.zx_meridional_mean(_as_f64(field)))


def deviation_meridional(field: Any, weights: Any | None = None) -> np.ndarray:
    """Deviation from meridional mean (legacy: zxdev).

    Uniform weights by default; pass Gaussian ``WL`` for Fortran match.
    """
    f = _as_f64(field)
    if weights is None:
        return np.asarray(_core.zx_deviation_meridional(f))
    return np.asarray(_core.zx_deviation_weighted(f, _as_f64(weights)))


def deviation_pressure(field: Any) -> np.ndarray:
    """Deviation from pressure/level mean (legacy: zxdevp, uniform)."""
    return np.asarray(_core.zx_deviation_pressure(_as_f64(field)))


def trig_lat(field: Any, lat_rad: Any, power: float = 1.0, scale: float = 1.0) -> np.ndarray:
    """``field * scale * cos(lat)^power`` (legacy: zxtrig cos form)."""
    return np.asarray(_core.zx_trig_lat(_as_f64(field), _as_f64(lat_rad), float(power), float(scale)))


def dlat_centered(field: Any, dlat_rad: float) -> np.ndarray:
    """Finite-difference ∂/∂φ on ZX lat axis (legacy: zxdlatf simple)."""
    return np.asarray(_core.zx_dlat_centered(_as_f64(field), float(dlat_rad)))


def gamma(
    t_ml: Any,
    pr_pa: Any,
    *,
    weighted: bool = False,
    rocp: float = 2.0 / 7.0,
    nlat: int | None = None,
) -> np.ndarray:
    """ZX static stability Γ (legacy: ``zxgam``).

    ``t_ml`` / ``pr_pa`` length ``nlev`` (meridional-mean T and pressure in Pa).
    Returns length ``nlev``, or ``(nlat, nlev)`` if ``nlat`` is set (broadcast).
    """
    t = np.asarray(t_ml, dtype=np.float64).ravel()
    pr = np.asarray(pr_pa, dtype=np.float64).ravel()
    nlev = t.size
    if pr.size != nlev or nlev < 2:
        raise ValueError("gamma: need matching t_ml, pr_pa with nlev>=2")
    dtdp = np.empty(nlev, dtype=np.float64)
    dtdp[0] = (t[1] - t[0]) / (pr[1] - pr[0])
    dtdp[-1] = (t[-1] - t[-2]) / (pr[-1] - pr[-2])
    if not weighted:
        for lev in range(1, nlev - 1):
            dtdp[lev] = (t[lev + 1] - t[lev - 1]) / (pr[lev + 1] - pr[lev - 1])
    else:
        for lev in range(1, nlev - 1):
            haut, bas = lev - 1, lev + 1
            xmem1 = (pr[lev] - pr[haut]) / (pr[bas] - pr[lev]) / (pr[bas] - pr[haut])
            xmem2 = (pr[bas] - pr[lev]) / (pr[lev] - pr[haut]) / (pr[bas] - pr[haut])
            dtdp[lev] = xmem1 * (t[bas] - t[lev]) + xmem2 * (t[lev] - t[haut])
    gam = rocp / (-pr * dtdp + rocp * t)
    if nlat is None:
        return gam
    return np.broadcast_to(gam[None, :], (int(nlat), nlev)).copy()


def streamfunction_v(
    v: Any,
    pr_pa: Any,
    cos_lat: Any,
    *,
    earth_radius: float = 6.371e6,
    g: float = 9.80616,
    nhem: int = 0,
    knots: bool = False,
) -> np.ndarray:
    """Meridional streamfunction from ZX V (legacy: ``zxpsi`` V-case).

    ``v`` shape ``(nlat, nlev)``; ``pr_pa`` length ``nlev`` (Pa, top→bottom);
    ``cos_lat`` length ``nlat``.
    """
    vv = _as_f64(v)
    if vv.ndim != 2:
        raise ValueError("streamfunction_v: v must be (nlat, nlev)")
    nlat, nlev = vv.shape
    pr = np.asarray(pr_pa, dtype=np.float64).ravel()
    cl = np.asarray(cos_lat, dtype=np.float64).ravel()
    if pr.size != nlev or cl.size != nlat:
        raise ValueError("streamfunction_v: pr/cos_lat size mismatch")
    tpag = np.pi * float(earth_radius) / float(g)
    if int(nhem) == 0:
        tpag *= 2.0
    const = tpag * (0.514444 if knots else 1.0)
    out = np.empty_like(vv)
    out[:, 0] = 0.5 * vv[:, 0] * pr[0] * const * cl
    for lev in range(1, nlev):
        dp = pr[lev] - pr[lev - 1]
        fact = const * cl * dp
        out[:, lev] = out[:, lev - 1] + 0.5 * (vv[:, lev] + vv[:, lev - 1]) * fact
    return out


def streamfunction_omega(
    omega: Any,
    cos_lat: Any,
    lat_rad: Any,
    *,
    earth_radius: float = 6.371e6,
    g: float = 9.80616,
    nhem: int = 0,
) -> np.ndarray:
    """Meridional streamfunction from ZX ω (legacy: ``zxpsi`` ω-case).

    Integrates north→south; northernmost latitude set to 0.
    Arrays ``(nlat, nlev)`` / length ``nlat``; latitudes S→N ordered.
    """
    om = _as_f64(omega)
    if om.ndim != 2:
        raise ValueError("streamfunction_omega: omega must be (nlat, nlev)")
    nlat, nlev = om.shape
    cl = np.asarray(cos_lat, dtype=np.float64).ravel()
    rad = np.asarray(lat_rad, dtype=np.float64).ravel()
    if cl.size != nlat or rad.size != nlat:
        raise ValueError("streamfunction_omega: lat arrays size mismatch")
    tpag = np.pi * float(earth_radius) / float(g)
    if int(nhem) == 0:
        tpag *= 2.0
    const = tpag * float(earth_radius)
    out = np.zeros_like(om)
    for lev in range(nlev):
        for j in range(nlat - 2, -1, -1):
            out[j, lev] = out[j + 1, lev] + 0.5 * (om[j + 1, lev] * cl[j + 1] + om[j, lev] * cl[j]) * const * (
                rad[j + 1] - rad[j]
            )
    return out


def divide(a: Any, b: Any) -> np.ndarray:
    """Elementwise ZX / δ̂ (legacy: ``zdhdiv``); zero denom → 0."""
    from boreal.stat.rdiag.arith import divide as _div

    return _div(a, b)
