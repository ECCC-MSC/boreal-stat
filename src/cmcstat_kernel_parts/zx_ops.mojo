"""Zonal cross-section kernels (legacy zxdev / zxmav / zxtrig family).

Arrays are trailing ``(..., nlat, nlev)`` unless noted. Classic ``ZONL`` I/O
and Gaussian latitude weights stay in Python / fixtures.
"""
from std.python import Python, PythonObject
from cmcstat_kernel_parts.core import ensure_float64_contig, empty_like_f64, ptr_f64, numpy_size


def _as_lat_lev(field: PythonObject) raises -> PythonObject:
    var np = Python.import_module("numpy")
    var f = np.ascontiguousarray(field, dtype=np.float64)
    if Int(py=f.ndim) < 2:
        raise Error("ZX arrays need at least (nlat, nlev)")
    return f


def zx_meridional_mean(field: PythonObject) raises -> PythonObject:
    """Mean over latitude → ``(..., nlev)`` (legacy: zxmav kernel, uniform)."""
    var np = Python.import_module("numpy")
    var f = _as_lat_lev(field)
    return np.asarray(f.mean(axis=-2), dtype=np.float64)


def zx_deviation_meridional(field: PythonObject) raises -> PythonObject:
    """``field - meridional_mean`` per level (legacy: zxdev, uniform weights).

    Classic zxdev uses Gaussian ``cos(lat)`` weights via GAUSSG; pass
    ``zx_deviation_weighted`` when matching Fortran listings.
    """
    var np = Python.import_module("numpy")
    var f = _as_lat_lev(field)
    var m = f.mean(axis=-2, keepdims=True)
    return np.asarray(f - m, dtype=np.float64)


def zx_deviation_weighted(
    field: PythonObject, weights: PythonObject
) raises -> PythonObject:
    """Weighted meridional-mean deviation (legacy: zxdev with WL).

    ``weights`` length ``nlat``; applied on axis ``-2``.
    """
    var np = Python.import_module("numpy")
    var f = _as_lat_lev(field)
    var w = np.ascontiguousarray(np.ravel(weights), dtype=np.float64)
    var nlat = Int(py=f.shape[-2])
    if Int(py=w.size) != nlat:
        raise Error("zx_deviation_weighted: weight length must equal nlat")
    var wsum = Float64(py=w.sum())
    if wsum == 0.0:
        raise Error("zx_deviation_weighted: zero weight sum")
    var wn = w / wsum
    # broadcast weights to (..., nlat, 1) then mean over lat
    var helper = Python.evaluate(
        "lambda f, wn: ("
        "f - (f * wn.reshape((1,) * (f.ndim - 2) + (-1, 1))).sum(axis=-2, keepdims=True))"
    )
    return np.asarray(helper(f, wn), dtype=np.float64)


def zx_deviation_pressure(field: PythonObject) raises -> PythonObject:
    """``field - mean_over_levels`` per latitude (legacy: zxdevp, uniform)."""
    var np = Python.import_module("numpy")
    var f = _as_lat_lev(field)
    var m = f.mean(axis=-1, keepdims=True)
    return np.asarray(f - m, dtype=np.float64)


def zx_trig_lat(
    field: PythonObject, lat_rad: PythonObject, power: PythonObject, scale: PythonObject
) raises -> PythonObject:
    """``field * scale * cos(lat)^power`` (legacy: zxtrig cos form).

    ``lat_rad`` length ``nlat``; broadcast on axis ``-2``.
    """
    var np = Python.import_module("numpy")
    var f = _as_lat_lev(field)
    var lat = np.ascontiguousarray(np.ravel(lat_rad), dtype=np.float64)
    var nlat = Int(py=f.shape[-2])
    if Int(py=lat.size) != nlat:
        raise Error("zx_trig_lat: lat length must equal nlat")
    var p = Float64(py=power)
    var s = Float64(py=scale)
    var fac = s * (np.cos(lat) ** p)
    var helper = Python.evaluate(
        "lambda f, fac: f * fac.reshape((1,) * (f.ndim - 2) + (-1, 1))"
    )
    return np.asarray(helper(f, fac), dtype=np.float64)


def zx_dlat_centered(
    field: PythonObject, dlat_rad: PythonObject
) raises -> PythonObject:
    """Centered finite-difference ∂/∂φ on ZX lat axis (legacy: zxdlatf simple).

    Trailing ``(..., nlat, nlev)``. One-sided at poles.
    """
    var np = Python.import_module("numpy")
    var f = _as_lat_lev(field)
    var dphi = Float64(py=dlat_rad)
    if dphi == 0.0:
        raise Error("zx_dlat_centered: dlat_rad must be nonzero")
    var nlat = Int(py=f.shape[-2])
    if nlat < 2:
        raise Error("zx_dlat_centered: need nlat>=2")
    var flat = np.ascontiguousarray(f.reshape(-1, nlat, Int(py=f.shape[-1])), dtype=np.float64)
    var leading = Int(py=flat.shape[0])
    var nlev = Int(py=flat.shape[2])
    var out = np.empty_like(flat)
    var pf = ptr_f64(flat)
    var po = ptr_f64(out)
    var inv1 = 1.0 / dphi
    var inv2 = 0.5 / dphi
    for L in range(leading):
        for k in range(nlev):
            var b0 = (L * nlat) * nlev + k
            # j=0
            po[b0] = (pf[b0 + nlev] - pf[b0]) * inv1
            for j in range(1, nlat - 1):
                var b = (L * nlat + j) * nlev + k
                po[b] = (pf[b + nlev] - pf[b - nlev]) * inv2
            var bl = (L * nlat + nlat - 1) * nlev + k
            po[bl] = (pf[bl] - pf[bl - nlev]) * inv1
    return np.asarray(out.reshape(f.shape), dtype=np.float64)
