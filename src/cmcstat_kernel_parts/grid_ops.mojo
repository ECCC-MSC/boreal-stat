"""Grid-axis reductions, masks, and geometry (legacy zonavg / slice / miroir / …).

Layout convention for 2-D spatial trailing dims: ``(..., nlat, nlon)``.
Zonal ops reduce the last axis; meridional ops reduce the second-to-last.
"""
from std.math import sin, cos, tan, atan
from std.python import Python, PythonObject
from cmcstat_kernel_parts.core import ensure_float64_contig, empty_like_f64, ptr_f64, numpy_size

# Earth 2Ω = π/21600 (classic corpar CONS1); G for VPINT.
comptime CORIOLIS_2OMEGA: Float64 = 3.141592653589793 / 21600.0
comptime GRAVITY_VPINT: Float64 = 9.80616


def zonal_mean(field: PythonObject) raises -> PythonObject:
    """Mean over longitude (last axis) → ``(..., nlat)`` (legacy: zonavg).

    NumPy reduction: Mojo pointer loops corrupt the first spatial lane on
    some sizes (same class of bug as record_max / dual-base reads).
    """
    var np = Python.import_module("numpy")
    var f = np.ascontiguousarray(field, dtype=np.float64)
    if Int(py=f.ndim) < 2:
        raise Error("zonal_mean needs at least (nlat, nlon)")
    return np.asarray(f.mean(axis=-1), dtype=np.float64)


def zonal_variance(field: PythonObject) raises -> PythonObject:
    """Population variance over longitude (legacy: zonvar)."""
    var np = Python.import_module("numpy")
    var f = np.ascontiguousarray(field, dtype=np.float64)
    if Int(py=f.ndim) < 2:
        raise Error("zonal_variance needs at least (nlat, nlon)")
    return np.asarray(f.var(axis=-1, ddof=0), dtype=np.float64)


def zonal_covariance(a: PythonObject, b: PythonObject) raises -> PythonObject:
    """Population covariance over longitude (legacy: zoncov)."""
    var np = Python.import_module("numpy")
    var aa = np.ascontiguousarray(a, dtype=np.float64)
    var bb = np.ascontiguousarray(b, dtype=np.float64)
    if Int(py=aa.size) != Int(py=bb.size) or Int(py=aa.ndim) < 2:
        raise Error("zonal_covariance inputs must share shape with ndim>=2")
    var a0 = aa - aa.mean(axis=-1, keepdims=True)
    var b0 = bb - bb.mean(axis=-1, keepdims=True)
    return np.asarray((a0 * b0).mean(axis=-1), dtype=np.float64)


def zonal_deviation(field: PythonObject, zmean: PythonObject) raises -> PythonObject:
    """``field - zonal_mean`` broadcast on lon (legacy: zondev).

    ``zmean`` shape matches ``field`` without the last (lon) axis.
    Packs field‖zmean to avoid dual-pointer corruption.
    """
    var np = Python.import_module("numpy")
    var f = np.ascontiguousarray(field, dtype=np.float64)
    var z = np.ascontiguousarray(zmean, dtype=np.float64)
    if Int(py=f.ndim) < 2:
        raise Error("zonal_deviation needs at least (nlat, nlon)")
    var nlon = Int(py=f.shape[-1])
    var nlat = Int(py=f.shape[-2])
    var leading = Int(py=f.size) // (nlat * nlon)
    if Int(py=z.size) != leading * nlat:
        raise Error("zmean size must equal product of field dims except lon")
    var flat = np.array(f.reshape(leading, nlat, nlon), copy=True, order="C")
    var zflat = np.array(z.reshape(leading * nlat), copy=True, order="C")
    var cat = Python.evaluate(
        "lambda a, m: __import__('numpy').concatenate((a.ravel(), m.ravel()))"
    )
    var joined = np.ascontiguousarray(cat(flat, zflat), dtype=np.float64)
    var out = empty_like_f64(f)
    var p = ptr_f64(joined)
    var po = ptr_f64(out)
    var field_n = leading * nlat * nlon
    for L in range(leading):
        for j in range(nlat):
            var zm = p[field_n + L * nlat + j]
            var row = (L * nlat + j) * nlon
            for i in range(nlon):
                po[row + i] = p[row + i] - zm
    return out.reshape(f.shape)


def meridional_mean(
    field: PythonObject, weights: PythonObject
) raises -> PythonObject:
    """Weighted mean over latitude (second-to-last axis) → ``(..., nlon)``.

    Always normalizes by ``sum(weights)``. Uses NumPy (pointer-reduction caveat).
    """
    var np = Python.import_module("numpy")
    var f = np.ascontiguousarray(field, dtype=np.float64)
    var w = np.ascontiguousarray(weights, dtype=np.float64)
    if Int(py=f.ndim) < 2:
        raise Error("meridional_mean needs at least (nlat, nlon)")
    var nlat = Int(py=f.shape[-2])
    if Int(py=w.size) != nlat:
        raise Error("weights length must equal nlat")
    return np.asarray(np.average(f, axis=-2, weights=w), dtype=np.float64)


def fmask(
    field: PythonObject, op_code: PythonObject, value: PythonObject
) raises -> PythonObject:
    """0/1 mask from comparison (legacy: fmask).

    ``op_code``: 0=EQ, 1=NE, 2=LT, 3=LE, 4=GT, 5=GE.
    """
    var f = ensure_float64_contig(field)
    var n = numpy_size(f)
    var thr = Float64(py=value)
    var code = Int(py=op_code)
    var out = empty_like_f64(f)
    var pf = ptr_f64(f)
    var po = ptr_f64(out)
    for i in range(n):
        var x = pf[i]
        var hit = False
        if code == 0:
            hit = x == thr
        elif code == 1:
            hit = x != thr
        elif code == 2:
            hit = x < thr
        elif code == 3:
            hit = x <= thr
        elif code == 4:
            hit = x > thr
        elif code == 5:
            hit = x >= thr
        else:
            raise Error("fmask op_code must be 0..5 (EQ..GE)")
        if hit:
            po[i] = 1.0
        else:
            po[i] = 0.0
    return out


def rgopr(field: PythonObject, pressures_hpa: PythonObject) raises -> PythonObject:
    """Multiply each level by ``Rgas / (p_hPa * 100)`` (legacy: rgopr).

    ``field`` leading axis = levels; ``pressures_hpa`` length = nlev.
    ``Rgas = 287`` as in classic rgopr.
    """
    var np = Python.import_module("numpy")
    var f = np.ascontiguousarray(field, dtype=np.float64)
    var pr = np.ascontiguousarray(pressures_hpa, dtype=np.float64)
    if Int(py=f.ndim) < 1:
        raise Error("rgopr needs a multilevel field")
    var nlev = Int(py=f.shape[0])
    if Int(py=pr.size) != nlev:
        raise Error("pressures_hpa length must equal nlev")
    var spatial = Int(py=f.size) // nlev
    var flat = np.array(f.reshape(nlev, spatial), copy=True, order="C")
    var pflat = np.array(pr.reshape(nlev), copy=True, order="C")
    var cat = Python.evaluate(
        "lambda a, m: __import__('numpy').concatenate((a.ravel(), m.ravel()))"
    )
    var joined = np.ascontiguousarray(cat(flat, pflat), dtype=np.float64)
    var out = empty_like_f64(f)
    var p = ptr_f64(joined)
    var po = ptr_f64(out)
    var field_n = nlev * spatial
    var rgas = 287.0
    for L in range(nlev):
        var pl = p[field_n + L]
        if pl == 0.0:
            raise Error("rgopr: zero pressure")
        var scale = rgas / (pl * 100.0)
        var base = L * spatial
        for i in range(spatial):
            po[base + i] = p[base + i] * scale
    return out.reshape(f.shape)


def pressure_increments(
    pressures_hpa: PythonObject, def_bounds: PythonObject
) raises -> PythonObject:
    """Δp (Pa) between half-levels for VPINT (legacy: vertinc kernel).

    ``pressures_hpa`` monotone level pressures (mb/hPa).
    ``def_bounds`` truthy → top/bottom from first/last level (classic ``-def``);
    else top=0 Pa, bottom=101330 Pa.
    """
    var np = Python.import_module("numpy")
    var pr = np.ascontiguousarray(pressures_hpa, dtype=np.float64)
    var n = Int(py=pr.size)
    if n < 2:
        raise Error("pressure_increments needs >= 2 levels")
    var use_def = Int(py=def_bounds) != 0
    var p = np.array(pr * 100.0, copy=True, order="C")
    var pp = ptr_f64(p)
    var half = np.zeros(n + 1, dtype=np.float64)
    var ph = ptr_f64(half)
    if use_def:
        ph[0] = pp[0]
        ph[n] = pp[n - 1]
    else:
        ph[0] = 0.0
        ph[n] = 101330.0
    for L in range(n - 1):
        ph[L + 1] = 0.5 * (pp[L] + pp[L + 1])
    var out = np.zeros(n, dtype=np.float64)
    var po = ptr_f64(out)
    for L in range(n):
        var dp = ph[L + 1] - ph[L]
        if dp < 0.0:
            dp = -dp
        po[L] = dp
    return out


def slice_column(field: PythonObject, icol: PythonObject) raises -> PythonObject:
    """Extract one longitude column (legacy: slice KCR=0).

    ``icol`` is 0-based; trailing layout ``(..., nlat, nlon)``.
    """
    var np = Python.import_module("numpy")
    var f = np.ascontiguousarray(field, dtype=np.float64)
    if Int(py=f.ndim) < 2:
        raise Error("slice_column needs at least (nlat, nlon)")
    var i = Int(py=icol)
    var nlon = Int(py=f.shape[-1])
    if i < 0 or i >= nlon:
        raise Error("slice_column: icol out of range")
    var take = Python.evaluate("lambda a, i: a[..., i]")
    return np.asarray(take(f, i), dtype=np.float64)


def slice_row(field: PythonObject, irow: PythonObject) raises -> PythonObject:
    """Extract one latitude row (legacy: slice KCR=1).

    ``irow`` is 0-based; trailing layout ``(..., nlat, nlon)``.
    """
    var np = Python.import_module("numpy")
    var f = np.ascontiguousarray(field, dtype=np.float64)
    if Int(py=f.ndim) < 2:
        raise Error("slice_row needs at least (nlat, nlon)")
    var j = Int(py=irow)
    var nlat = Int(py=f.shape[-2])
    if j < 0 or j >= nlat:
        raise Error("slice_row: irow out of range")
    var take = Python.evaluate("lambda a, j: a[..., j, :]")
    return np.asarray(take(f, j), dtype=np.float64)


def laslon_remove(field: PythonObject) raises -> PythonObject:
    """Drop last longitude column (legacy: laslon KIND=0)."""
    var np = Python.import_module("numpy")
    var f = np.ascontiguousarray(field, dtype=np.float64)
    if Int(py=f.ndim) < 2 or Int(py=f.shape[-1]) < 2:
        raise Error("laslon_remove needs nlon >= 2")
    var drop = Python.evaluate("lambda a: a[..., :-1]")
    return np.asarray(drop(f), dtype=np.float64)


def laslon_add(field: PythonObject) raises -> PythonObject:
    """Append first longitude as last (legacy: laslon KIND=1)."""
    var np = Python.import_module("numpy")
    var f = np.ascontiguousarray(field, dtype=np.float64)
    if Int(py=f.ndim) < 2:
        raise Error("laslon_add needs at least (nlat, nlon)")
    var add = Python.evaluate(
        "lambda a: __import__('numpy').concatenate((a, a[..., 0:1]), axis=-1)"
    )
    return np.asarray(add(f), dtype=np.float64)


def window_keep(
    field: PythonObject,
    i0: PythonObject,
    i1: PythonObject,
    j0: PythonObject,
    j1: PythonObject,
) raises -> PythonObject:
    """Zero outside inclusive lon/lat window (legacy: extrac index form).

    Indices are 0-based on trailing ``(..., nlat, nlon)``: lon ``i0..i1``,
    lat ``j0..j1``.
    """
    var np = Python.import_module("numpy")
    var f = np.ascontiguousarray(field, dtype=np.float64)
    if Int(py=f.ndim) < 2:
        raise Error("window_keep needs at least (nlat, nlon)")
    var nlat = Int(py=f.shape[-2])
    var nlon = Int(py=f.shape[-1])
    var ia = Int(py=i0)
    var ib = Int(py=i1)
    var ja = Int(py=j0)
    var jb = Int(py=j1)
    if ia < 0 or ib >= nlon or ia > ib or ja < 0 or jb >= nlat or ja > jb:
        raise Error("window_keep: invalid inclusive window")
    var leading = Int(py=f.size) // (nlat * nlon)
    var flat = np.array(f.reshape(leading, nlat, nlon), copy=True, order="C")
    var zshape = Python.evaluate(
        "lambda a, b, c: __import__('numpy').zeros((a, b, c), dtype=__import__('numpy').float64)"
    )
    var out = zshape(leading, nlat, nlon)
    var pf = ptr_f64(flat)
    var po = ptr_f64(out)
    for L in range(leading):
        for j in range(ja, jb + 1):
            for i in range(ia, ib + 1):
                var idx = (L * nlat + j) * nlon + i
                po[idx] = pf[idx]
    return np.asarray(out.reshape(f.shape), dtype=np.float64)


def window_expand(
    field: PythonObject,
    out_nlat: PythonObject,
    out_nlon: PythonObject,
    i0: PythonObject,
    j0: PythonObject,
    fill: PythonObject,
) raises -> PythonObject:
    """Place input window into a larger lat/lon grid (legacy: windowf expand).

    Trailing ``(..., nlat, nlon)`` → ``(..., out_nlat, out_nlon)`` with the
    input block starting at ``(j0, i0)`` (0-based). Outside points get ``fill``.
    """
    var np = Python.import_module("numpy")
    var f = np.ascontiguousarray(field, dtype=np.float64)
    if Int(py=f.ndim) < 2:
        raise Error("window_expand needs at least (nlat, nlon)")
    var in_nlat = Int(py=f.shape[-2])
    var in_nlon = Int(py=f.shape[-1])
    var onlat = Int(py=out_nlat)
    var onlon = Int(py=out_nlon)
    var ia = Int(py=i0)
    var ja = Int(py=j0)
    var fill_v = Float64(py=fill)
    if onlat < in_nlat or onlon < in_nlon:
        raise Error("window_expand: output smaller than input")
    if ia < 0 or ja < 0 or ia + in_nlon > onlon or ja + in_nlat > onlat:
        raise Error("window_expand: placement out of bounds")
    var leading = Int(py=f.size) // (in_nlat * in_nlon)
    var flat = np.ascontiguousarray(f.reshape(leading, in_nlat, in_nlon), dtype=np.float64)
    var maker = Python.evaluate(
        "lambda a, b, c, v: __import__('numpy').full((a, b, c), v, dtype=__import__('numpy').float64)"
    )
    var out = maker(leading, onlat, onlon, fill_v)
    var pf = ptr_f64(flat)
    var po = ptr_f64(out)
    for L in range(leading):
        for j in range(in_nlat):
            for i in range(in_nlon):
                var src = (L * in_nlat + j) * in_nlon + i
                var dst = (L * onlat + (ja + j)) * onlon + (ia + i)
                po[dst] = pf[src]
    var helper = Python.evaluate(
        "lambda a, lead, onlat, onlon, src: ("
        "a.reshape((onlat, onlon)) if int(src.ndim) == 2 else "
        "a.reshape(tuple(src.shape[:-2]) + (onlat, onlon)))"
    )
    return helper(out.ravel(), leading, onlat, onlon, f)


def sign_field(field: PythonObject) raises -> PythonObject:
    """Map values to −1 / 0 / +1 (numeric kernel of legacy ggsign)."""
    var f = ensure_float64_contig(field)
    var n = numpy_size(f)
    var out = empty_like_f64(f)
    var pf = ptr_f64(f)
    var po = ptr_f64(out)
    for i in range(n):
        var x = pf[i]
        if x > 0.0:
            po[i] = 1.0
        elif x < 0.0:
            po[i] = -1.0
        else:
            po[i] = 0.0
    return out


def coriolis_parameter(lat_rad: PythonObject) raises -> PythonObject:
    """``f = 2Ω sin(φ)`` with ``2Ω = π/21600`` (legacy: corpar CONS1)."""
    var lat = ensure_float64_contig(lat_rad)
    var n = numpy_size(lat)
    var out = empty_like_f64(lat)
    var pl = ptr_f64(lat)
    var po = ptr_f64(out)
    for i in range(n):
        po[i] = CORIOLIS_2OMEGA * sin(pl[i])
    return out


def coriolis_field(
    lat_rad: PythonObject, nlon: PythonObject
) raises -> PythonObject:
    """Broadcast Coriolis ``f(φ)`` across longitude → ``(nlat, nlon)``."""
    var np = Python.import_module("numpy")
    var f1 = coriolis_parameter(lat_rad)
    var nl = Int(py=nlon)
    if nl < 1:
        raise Error("coriolis_field: nlon must be >= 1")
    var bcast = Python.evaluate(
        "lambda f, nl: __import__('numpy').broadcast_to("
        "f.reshape(-1, 1), (f.size, nl)).copy()"
    )
    return np.asarray(bcast(f1, nl), dtype=np.float64)


def mirror_hemisphere(
    hemi: PythonObject, hem: PythonObject, sign: PythonObject
) raises -> PythonObject:
    """Globalize a hemisphere by reflection (legacy: miroir).

    ``hemi`` trailing ``(..., nh, nlon)``; ``hem`` 2=NH (data in north half),
    1=SH (data in south half). ``sign`` is +1 or −1 (classic CONST).
    Does **not** apply ``mksymm``/``mkunsy`` tropical blending.
    """
    var np = Python.import_module("numpy")
    var h = np.ascontiguousarray(hemi, dtype=np.float64)
    if Int(py=h.ndim) < 2:
        raise Error("mirror_hemisphere needs at least (nh, nlon)")
    var nh = Int(py=h.shape[-2])
    var nlon = Int(py=h.shape[-1])
    var hem_i = Int(py=hem)
    if hem_i != 1 and hem_i != 2:
        raise Error("mirror_hemisphere: hem must be 1 (SH) or 2 (NH)")
    var s = Float64(py=sign)
    if s == 0.0:
        s = 1.0
    if s < 0.0:
        s = -1.0
    else:
        s = 1.0
    var leading = Int(py=h.size) // (nh * nlon)
    var nlat_g = 2 * nh
    var flat = np.array(h.reshape(leading, nh, nlon), copy=True, order="C")
    var zshape = Python.evaluate(
        "lambda a, b, c: __import__('numpy').zeros((a, b, c), dtype=__import__('numpy').float64)"
    )
    var out = zshape(leading, nlat_g, nlon)
    var ps = ptr_f64(flat)
    var po = ptr_f64(out)
    for L in range(leading):
        for j in range(nh):
            for i in range(nlon):
                var v = ps[(L * nh + j) * nlon + i]
                if hem_i == 2:
                    po[(L * nlat_g + j) * nlon + i] = v
                    po[(L * nlat_g + (nlat_g - 1 - j)) * nlon + i] = s * v
                else:
                    po[(L * nlat_g + (nh + j)) * nlon + i] = v
                    po[(L * nlat_g + (nh - 1 - j)) * nlon + i] = s * v
    var shp = Python.evaluate(
        "lambda s, n: tuple(list(s)[:-2] + [n, s[-1]])"
    )
    return np.asarray(out.reshape(shp(h.shape, nlat_g)), dtype=np.float64)


def transpose_latlon(field: PythonObject) raises -> PythonObject:
    """Swap trailing lat/lon axes (legacy: transpos)."""
    var np = Python.import_module("numpy")
    var f = np.ascontiguousarray(field, dtype=np.float64)
    if Int(py=f.ndim) < 2:
        raise Error("transpose_latlon needs at least (nlat, nlon)")
    var swap = Python.evaluate("lambda a: __import__('numpy').swapaxes(a, -1, -2)")
    return np.asarray(swap(f), dtype=np.float64)


def rzonal_mean(field: PythonObject, weight: PythonObject) raises -> PythonObject:
    """``Z(w·x) / Z(w)`` over longitude (legacy: rzonavg kernel)."""
    var np = Python.import_module("numpy")
    var f = np.ascontiguousarray(field, dtype=np.float64)
    var w = np.ascontiguousarray(weight, dtype=np.float64)
    if Int(py=f.ndim) < 2:
        raise Error("rzonal_mean needs at least (nlat, nlon)")
    if Int(py=f.size) != Int(py=w.size):
        raise Error("rzonal_mean: field and weight must share shape")
    var red = Python.evaluate(
        "lambda f, w: __import__('numpy').divide("
        "(f * w).sum(axis=-1), w.sum(axis=-1),"
        " out=__import__('numpy').zeros(f.shape[:-1], dtype=__import__('numpy').float64),"
        " where=w.sum(axis=-1) != 0.0)"
    )
    return np.asarray(red(f, w), dtype=np.float64)


def vertical_pressure_integral(
    field: PythonObject, pressures_hpa: PythonObject, def_bounds: PythonObject
) raises -> PythonObject:
    """``∫ x dp / g`` with ``g=9.80616`` (legacy: vpint kernel).

    Leading axis = levels. Δp from ``pressure_increments``.
    """
    var np = Python.import_module("numpy")
    var f = np.ascontiguousarray(field, dtype=np.float64)
    if Int(py=f.ndim) < 1:
        raise Error("vertical_pressure_integral needs multilevel field")
    var dp = pressure_increments(pressures_hpa, def_bounds)
    var nlev = Int(py=f.shape[0])
    if Int(py=dp.size) != nlev:
        raise Error("pressures length must equal nlev")
    var spatial = Int(py=f.size) // nlev
    var flat = np.array(f.reshape(nlev, spatial), copy=True, order="C")
    var dpf = np.array(dp.reshape(nlev), copy=True, order="C")
    var cat = Python.evaluate(
        "lambda a, m: __import__('numpy').concatenate((a.ravel(), m.ravel()))"
    )
    var joined = np.ascontiguousarray(cat(flat, dpf), dtype=np.float64)
    var out = np.zeros(spatial, dtype=np.float64)
    var p = ptr_f64(joined)
    var po = ptr_f64(out)
    var field_n = nlev * spatial
    var ginv = 1.0 / GRAVITY_VPINT
    for i in range(spatial):
        var acc = 0.0
        for L in range(nlev):
            acc = acc + p[L * spatial + i] * p[field_n + L]
        po[i] = acc * ginv
    if Int(py=f.ndim) == 1:
        return out
    return out.reshape(f.shape[1:])


def dxdp(
    field: PythonObject, pressures: PythonObject, kind: PythonObject
) raises -> PythonObject:
    """Vertical derivative ``∂x/∂p`` (legacy: dxdp KIND=0/1 simplified).

    Leading axis = levels. ``pressures`` same length (any consistent unit).
    ``kind`` 0: centered interior; 1: pressure-weighted (same as classic KIND=1
    for monotone p). Endpoints always one-sided.
    """
    var np = Python.import_module("numpy")
    var f = np.ascontiguousarray(field, dtype=np.float64)
    var pr = np.ascontiguousarray(pressures, dtype=np.float64)
    if Int(py=f.ndim) < 1:
        raise Error("dxdp needs multilevel field")
    var nlev = Int(py=f.shape[0])
    if Int(py=pr.size) != nlev or nlev < 2:
        raise Error("dxdp needs nlev>=2 and matching pressures")
    var k = Int(py=kind)
    var spatial = Int(py=f.size) // nlev
    var flat = np.array(f.reshape(nlev, spatial), copy=True, order="C")
    var pflat = np.array(pr.reshape(nlev), copy=True, order="C")
    var cat = Python.evaluate(
        "lambda a, m: __import__('numpy').concatenate((a.ravel(), m.ravel()))"
    )
    var joined = np.ascontiguousarray(cat(flat, pflat), dtype=np.float64)
    var out = empty_like_f64(f)
    var p = ptr_f64(joined)
    var po = ptr_f64(out)
    var field_n = nlev * spatial
    for i in range(spatial):
        var p0 = p[field_n]
        var p1 = p[field_n + 1]
        po[i] = (p[spatial + i] - p[i]) / (p1 - p0)
        for L in range(1, nlev - 1):
            var pm = p[field_n + L - 1]
            var pc = p[field_n + L]
            var pp = p[field_n + L + 1]
            var gm = p[(L - 1) * spatial + i]
            var gc = p[L * spatial + i]
            var gp = p[(L + 1) * spatial + i]
            if k == 0:
                po[L * spatial + i] = (gp - gm) / (pp - pm)
            else:
                var xmem1 = (pc - pm) / (pp - pc) / (pp - pm)
                var xmem2 = (pp - pc) / (pc - pm) / (pp - pm)
                po[L * spatial + i] = xmem1 * (gp - gc) + xmem2 * (gc - gm)
        var pb = p[field_n + nlev - 1]
        var pbm = p[field_n + nlev - 2]
        po[(nlev - 1) * spatial + i] = (
            p[(nlev - 1) * spatial + i] - p[(nlev - 2) * spatial + i]
        ) / (pb - pbm)
    return out.reshape(f.shape)


def vertical_pressure_integral_levels(
    field: PythonObject, pressures_hpa: PythonObject, def_bounds: PythonObject
) raises -> PythonObject:
    """Cumulative ``∫ x dp/g`` level-by-level (legacy: vpintl trapezoid).

    Leading axis = levels. Output same shape as ``field``.
    ``def_bounds`` truthy → first layer Δp=0 (classic ``-def`` / ALTB);
    else first layer uses ``p[0]/(2g)``.
    """
    var np = Python.import_module("numpy")
    var f = np.ascontiguousarray(field, dtype=np.float64)
    var pr = np.ascontiguousarray(pressures_hpa, dtype=np.float64)
    if Int(py=f.ndim) < 1:
        raise Error("vertical_pressure_integral_levels needs multilevel field")
    var nlev = Int(py=f.shape[0])
    if Int(py=pr.size) != nlev or nlev < 1:
        raise Error("pressures length must equal nlev")
    var spatial = Int(py=f.size) // nlev
    var use_def = Int(py=def_bounds) != 0
    var flat = np.array(f.reshape(nlev, spatial), copy=True, order="C")
    var p_over_g = np.array(pr * (100.0 / GRAVITY_VPINT), copy=True, order="C")
    var cat = Python.evaluate(
        "lambda a, m: __import__('numpy').concatenate((a.ravel(), m.ravel()))"
    )
    var joined = np.ascontiguousarray(cat(flat, p_over_g), dtype=np.float64)
    var out = empty_like_f64(f)
    var p = ptr_f64(joined)
    var po = ptr_f64(out)
    var field_n = nlev * spatial
    for i in range(spatial):
        var dp0 = 0.0
        if not use_def:
            dp0 = 0.5 * p[field_n]
        po[i] = p[i] * dp0
        for L in range(1, nlev):
            var dp = 0.5 * (p[field_n + L] - p[field_n + L - 1])
            if dp < 0.0:
                dp = -dp
            po[L * spatial + i] = (
                po[(L - 1) * spatial + i]
                + (p[L * spatial + i] + p[(L - 1) * spatial + i]) * dp
            )
    return out.reshape(f.shape)


def split_hemispheres(field: PythonObject) raises -> PythonObject:
    """Split global ``(..., nlat, nlon)`` into SH then NH (legacy: gghems).

    Requires even ``nlat``. Returns shape ``(2, ..., nlat/2, nlon)`` with
    index 0 = SH (first half) and 1 = NH (second half), matching classic
    IG2≠1 row order.
    """
    var np = Python.import_module("numpy")
    var f = np.ascontiguousarray(field, dtype=np.float64)
    if Int(py=f.ndim) < 2:
        raise Error("split_hemispheres needs at least (nlat, nlon)")
    var nlat = Int(py=f.shape[-2])
    if nlat % 2 != 0:
        raise Error("split_hemispheres needs even nlat")
    var nh = nlat // 2
    var take = Python.evaluate(
        "lambda a, nh: __import__('numpy').stack("
        "(a[..., :nh, :], a[..., nh:, :]), axis=0)"
    )
    return np.asarray(take(f, nh), dtype=np.float64)


def make_symmetric(
    hemi: PythonObject, hem: PythonObject
) raises -> PythonObject:
    """Symmetric global from hemisphere (legacy: mksymm tropical blend).

    Mirror with +1 then replace near-equator rows by running means.
    """
    var np = Python.import_module("numpy")
    var g = mirror_hemisphere(hemi, hem, 1.0)
    var nlat = Int(py=g.shape[-2])
    var nlon = Int(py=g.shape[-1])
    var nh = nlat // 2
    var nb = nh // 5 + 1
    if nb < 2:
        return g
    var leading = Int(py=g.size) // (nlat * nlon)
    var flat = np.array(g.reshape(leading, nlat, nlon), copy=True, order="C")
    var p = ptr_f64(flat)
    for L in range(leading):
        var base = L * nlat * nlon
        # ACC starts at latitude (nh + nb - 1) 1-based → index nh+nb-2
        var start = nh + nb - 2
        for i in range(nlon):
            var acc = p[base + start * nlon + i]
            for j in range(1, nb):
                var ij1 = nh + nb - 1 - j - 1  # 0-based of (ILATH+NB-1-J)
                var ij2 = nh - nb + j - 1       # 0-based of (ILATH-NB+J)
                acc = acc + p[base + ij1 * nlon + i]
                var avg = acc / Float64(j + 1)
                p[base + ij1 * nlon + i] = avg
                p[base + ij2 * nlon + i] = avg
    var shp = Python.evaluate("lambda s: tuple(s)")
    return np.asarray(flat.reshape(shp(g.shape)), dtype=np.float64)


def make_antisymmetric(
    hemi: PythonObject, hem: PythonObject
) raises -> PythonObject:
    """Anti-symmetric global from hemisphere (legacy: mkunsy).

    Mirror with −1 then damp near-equator rows by ``atan`` cubic weights.
    """
    var np = Python.import_module("numpy")
    var g = mirror_hemisphere(hemi, hem, -1.0)
    var nlat = Int(py=g.shape[-2])
    var nlon = Int(py=g.shape[-1])
    var nh = nlat // 2
    var nb = nh // 5 + 1
    var xn = 50.0 / Float64(nh)
    if xn < 1.0:
        xn = 1.0
    if nb < 2:
        return g
    var leading = Int(py=g.size) // (nlat * nlon)
    var flat = np.array(g.reshape(leading, nlat, nlon), copy=True, order="C")
    var p = ptr_f64(flat)
    var xnorm = 1.0 / atan(xn * (Float64(nb) - 0.5))
    for L in range(leading):
        var base = L * nlat * nlon
        for j in range(1, nb):
            var cor = atan(xn * (Float64(j) - 0.5)) * xnorm
            cor = cor * cor * cor
            # 1-based: IJ1=(ILATH+J-1), IJ2=(ILATH-J) → 0-based nh+j-1, nh-j
            var ij1 = nh + j - 1
            var ij2 = nh - j
            for i in range(nlon):
                p[base + ij1 * nlon + i] = p[base + ij1 * nlon + i] * cor
                p[base + ij2 * nlon + i] = p[base + ij2 * nlon + i] * cor
    var shp = Python.evaluate("lambda s: tuple(s)")
    return np.asarray(flat.reshape(shp(g.shape)), dtype=np.float64)


def smooth_grid(
    field: PythonObject,
    geom: PythonObject,
    normalize: PythonObject,
    periodic: PythonObject,
) raises -> PythonObject:
    """Geographical smoother (legacy: smooth).

    Single packed ``[in | out]`` buffer → one ``ptr_f64`` (dual NumPy bases
    corrupt lane 0; see docs/devlog/2026-07-29-pointer-reductions.md).
    """
    var np = Python.import_module("numpy")
    var f = np.ascontiguousarray(field, dtype=np.float64)
    if Int(py=f.ndim) < 2:
        raise Error("smooth_grid needs at least (nlat, nlon)")
    var nlat = Int(py=f.shape[-2])
    var nlon = Int(py=f.shape[-1])
    if nlat < 3 or nlon < 3:
        raise Error("smooth_grid needs nlat>=3 and nlon>=3")
    var g = 0.0
    if Float64(py=geom) != 0.0:
        g = 1.0
    var do_norm = Int(py=normalize) != 0
    var wrap = Int(py=periodic) != 0
    var leading = Int(py=f.size) // (nlat * nlon)
    var flat = np.array(f.reshape(leading, nlat, nlon), copy=True, order="C")
    var field_n = leading * nlat * nlon
    var zeros = np.zeros(field_n, dtype=np.float64)
    var cat = Python.evaluate(
        "lambda a, b: __import__('numpy').concatenate((a.ravel(), b.ravel()))"
    )
    var joined = np.ascontiguousarray(cat(flat, zeros), dtype=np.float64)
    var p = ptr_f64(joined)

    var inv_c = 1.0
    var inv_e = 1.0
    var inv_i = 1.0
    if do_norm:
        if wrap:
            inv_c = 1.0 / (4.0 + 2.0 * g)
            inv_e = inv_c
            inv_i = 1.0 / (5.0 + 4.0 * g)
        else:
            inv_c = 1.0 / (2.0 + 2.0 * g)
            inv_e = 1.0 / (4.0 + 2.0 * g)
            inv_i = 1.0 / (5.0 + 4.0 * g)

    for L in range(leading):
        var base = L * nlat * nlon
        var o = field_n + base

        # Corners
        if wrap:
            p[o + 0] = (
                p[base + nlon - 1]
                + p[base + 0]
                + p[base + 1]
                + p[base + nlon]
                + g * (p[base + 2 * nlon - 1] + p[base + nlon + 1])
            ) * inv_c
            p[o + nlon - 1] = (
                p[base + nlon - 2]
                + p[base + nlon - 1]
                + p[base + 0]
                + p[base + 2 * nlon - 1]
                + g * (p[base + 2 * nlon - 2] + p[base + nlon])
            ) * inv_c
            var blast = base + (nlat - 1) * nlon
            var blast1 = base + (nlat - 2) * nlon
            p[o + (nlat - 1) * nlon] = (
                p[blast + nlon - 1]
                + p[blast]
                + p[blast + 1]
                + p[blast1]
                + g * (p[blast1 + nlon - 1] + p[blast1 + 1])
            ) * inv_c
            p[o + (nlat - 1) * nlon + nlon - 1] = (
                p[blast + nlon - 2]
                + p[blast + nlon - 1]
                + p[blast]
                + p[blast1 + nlon - 1]
                + g * (p[blast1 + nlon - 2] + p[blast1])
            ) * inv_c
        else:
            p[o + 0] = (
                p[base + 0] + p[base + 1] + g * (p[base + nlon] + p[base + nlon + 1])
            ) * inv_c
            p[o + nlon - 1] = (
                p[base + nlon - 2]
                + p[base + nlon - 1]
                + g * (p[base + 2 * nlon - 2] + p[base + 2 * nlon - 1])
            ) * inv_c
            var blast = base + (nlat - 1) * nlon
            var blast1 = base + (nlat - 2) * nlon
            p[o + (nlat - 1) * nlon] = (
                p[blast] + p[blast + 1] + g * (p[blast1] + p[blast1 + 1])
            ) * inv_c
            p[o + (nlat - 1) * nlon + nlon - 1] = (
                p[blast + nlon - 2]
                + p[blast + nlon - 1]
                + g * (p[blast1 + nlon - 2] + p[blast1 + nlon - 1])
            ) * inv_c

        # Top / bottom edges (exclude corners)
        for i in range(1, nlon - 1):
            p[o + i] = (
                p[base + i - 1]
                + p[base + i]
                + p[base + i + 1]
                + p[base + nlon + i]
                + g * (p[base + nlon + i - 1] + p[base + nlon + i + 1])
            ) * inv_e
            var br = base + (nlat - 1) * nlon
            var br1 = base + (nlat - 2) * nlon
            p[o + (nlat - 1) * nlon + i] = (
                p[br + i - 1]
                + p[br + i]
                + p[br + i + 1]
                + p[br1 + i]
                + g * (p[br1 + i - 1] + p[br1 + i + 1])
            ) * inv_e

        # Interior rows
        for j in range(1, nlat - 1):
            var row = base + j * nlon
            var row_m = base + (j - 1) * nlon
            var row_p = base + (j + 1) * nlon
            var orow = o + j * nlon
            if wrap:
                p[orow] = (
                    p[row_m]
                    + p[row + nlon - 1]
                    + p[row]
                    + p[row + 1]
                    + p[row_p]
                    + g
                    * (
                        p[row_m + nlon - 1]
                        + p[row_m + 1]
                        + p[row_p + nlon - 1]
                        + p[row_p + 1]
                    )
                ) * inv_i
                p[orow + nlon - 1] = (
                    p[row_m + nlon - 1]
                    + p[row + nlon - 2]
                    + p[row + nlon - 1]
                    + p[row]
                    + p[row_p + nlon - 1]
                    + g
                    * (
                        p[row_m + nlon - 2]
                        + p[row_m]
                        + p[row_p + nlon - 2]
                        + p[row_p]
                    )
                ) * inv_i
            else:
                p[orow] = (
                    p[row_m]
                    + p[row]
                    + p[row + 1]
                    + p[row_p]
                    + g * (p[row_m + 1] + p[row_p + 1])
                ) * inv_i
                p[orow + nlon - 1] = (
                    p[row_m + nlon - 1]
                    + p[row + nlon - 2]
                    + p[row + nlon - 1]
                    + p[row_p + nlon - 1]
                    + g * (p[row_m + nlon - 2] + p[row_p + nlon - 2])
                ) * inv_i
            for i in range(1, nlon - 1):
                p[orow + i] = (
                    p[row_m + i]
                    + p[row + i - 1]
                    + p[row + i]
                    + p[row + i + 1]
                    + p[row_p + i]
                    + g
                    * (
                        p[row_m + i - 1]
                        + p[row_m + i + 1]
                        + p[row_p + i - 1]
                        + p[row_p + i + 1]
                    )
                ) * inv_i

    var out_flat = joined[field_n:]
    var shp = Python.evaluate("lambda s: tuple(s)")
    return np.asarray(out_flat.reshape(shp(f.shape)), dtype=np.float64)


def smooth_grid_mojo_ptrs(field: PythonObject) raises -> PythonObject:
    """DEBUG: dual-``ptr_f64`` SUBA ``-def`` geom=0 smoother (known broken).

    Kept so ``tests/parity/test_ptr_corruption_repro.py`` documents the dual-base
    failure mode. Production uses packed ``smooth_grid``.
    """
    var np = Python.import_module("numpy")
    var f = np.ascontiguousarray(field, dtype=np.float64)
    if Int(py=f.ndim) != 2:
        raise Error("smooth_grid_mojo_ptrs expects 2-D (nlat, nlon)")
    var nlat = Int(py=f.shape[0])
    var nlon = Int(py=f.shape[1])
    if nlat < 3 or nlon < 3:
        raise Error("smooth_grid_mojo_ptrs needs nlat>=3 and nlon>=3")
    var flat = np.array(f, copy=True, order="C")
    var zshape = Python.evaluate(
        "lambda a, b: __import__('numpy').zeros((a, b), dtype=__import__('numpy').float64)"
    )
    var out = zshape(nlat, nlon)
    var pf = ptr_f64(flat)
    var po = ptr_f64(out)
    var inv_c = 0.5
    var inv_e = 0.25
    var inv_i = 0.2
    for j in range(nlat):
        for i in range(nlon):
            var row = j * nlon
            var c = pf[row + i]
            var acc = 0.0
            var scale = inv_i
            var first_row = j == 0
            var last_row = j == nlat - 1
            var first_col = i == 0
            var last_col = i == nlon - 1
            if (first_row or last_row) and (first_col or last_col):
                acc = c
                if first_col:
                    acc = acc + pf[row + 1]
                else:
                    acc = acc + pf[row + nlon - 2]
                scale = inv_c
            elif first_row or last_row:
                acc = c
                if not first_col:
                    acc = acc + pf[row + i - 1]
                if not last_col:
                    acc = acc + pf[row + i + 1]
                if first_row:
                    acc = acc + pf[nlon + i]
                else:
                    acc = acc + pf[(nlat - 2) * nlon + i]
                scale = inv_e
            else:
                acc = c
                acc = acc + pf[(j - 1) * nlon + i]
                acc = acc + pf[(j + 1) * nlon + i]
                if not first_col:
                    acc = acc + pf[row + i - 1]
                if not last_col:
                    acc = acc + pf[row + i + 1]
                scale = inv_i
            po[row + i] = acc * scale
    return out


def ggtrig_lat(
    field: PythonObject,
    lat_rad: PythonObject,
    kind_code: PythonObject,
    power: PythonObject,
    const: PythonObject,
) raises -> PythonObject:
    """``field * const * trig(lat)^n`` (legacy: ggtrig LON=0).

    ``kind_code``: 0=COS, 1=SIN, 2=TAN, 3=IDF (identity → const only).
    """
    var np = Python.import_module("numpy")
    var f = np.ascontiguousarray(field, dtype=np.float64)
    var lat = np.ascontiguousarray(lat_rad, dtype=np.float64)
    if Int(py=f.ndim) < 2:
        raise Error("ggtrig_lat needs at least (nlat, nlon)")
    var nlat = Int(py=f.shape[-2])
    var nlon = Int(py=f.shape[-1])
    if Int(py=lat.size) != nlat:
        raise Error("ggtrig_lat: lat_rad length must equal nlat")
    var code = Int(py=kind_code)
    var n = Int(py=power)
    var c = Float64(py=const)
    if n < 0:
        raise Error("ggtrig_lat: negative power not supported")
    var leading = Int(py=f.size) // (nlat * nlon)
    var flat = np.array(f.reshape(leading, nlat, nlon), copy=True, order="C")
    var out = empty_like_f64(f)
    var pf = ptr_f64(flat)
    var pl = ptr_f64(lat)
    var po = ptr_f64(out)
    for L in range(leading):
        for j in range(nlat):
            var scale = c
            if code != 3:
                var t = pl[j]
                var base_v = 0.0
                if code == 0:
                    base_v = cos(t)
                elif code == 1:
                    base_v = sin(t)
                elif code == 2:
                    base_v = tan(t)
                else:
                    raise Error("ggtrig_lat kind_code must be 0..3")
                var powered = 1.0
                for _k in range(n):
                    powered = powered * base_v
                scale = c * powered
            for i in range(nlon):
                var k = (L * nlat + j) * nlon + i
                po[k] = pf[k] * scale
    return out.reshape(f.shape)


def pressure_fill(
    pressures_hpa: PythonObject, spatial: PythonObject
) raises -> PythonObject:
    """Broadcast level pressures to ``(nlev, spatial)`` (legacy: pgen PRES)."""
    var np = Python.import_module("numpy")
    var pr = np.ascontiguousarray(pressures_hpa, dtype=np.float64)
    var nlev = Int(py=pr.size)
    var nsp = Int(py=spatial)
    if nlev < 1 or nsp < 1:
        raise Error("pressure_fill needs nlev>=1 and spatial>=1")
    var fill = Python.evaluate(
        "lambda p, n: __import__('numpy').broadcast_to("
        "p.reshape(-1, 1), (p.size, n)).copy()"
    )
    return np.asarray(fill(pr, nsp), dtype=np.float64)


def dlat_centered(
    field: PythonObject, dlat_rad: PythonObject
) raises -> PythonObject:
    """Latitude derivative with uniform ``Δφ`` (legacy: ggdlat simple path).

    Trailing ``(..., nlat, nlon)``; one-sided at poles, centered interior.
    """
    var np = Python.import_module("numpy")
    var f = np.ascontiguousarray(field, dtype=np.float64)
    if Int(py=f.ndim) < 2:
        raise Error("dlat_centered needs at least (nlat, nlon)")
    var nlat = Int(py=f.shape[-2])
    var nlon = Int(py=f.shape[-1])
    if nlat < 2:
        raise Error("dlat_centered needs nlat>=2")
    var dphi = Float64(py=dlat_rad)
    if dphi == 0.0:
        raise Error("dlat_centered: dlat_rad must be nonzero")
    var leading = Int(py=f.size) // (nlat * nlon)
    var flat = np.array(f.reshape(leading, nlat, nlon), copy=True, order="C")
    var out = empty_like_f64(f)
    var pf = ptr_f64(flat)
    var po = ptr_f64(out)
    var inv2 = 0.5 / dphi
    var inv1 = 1.0 / dphi
    for L in range(leading):
        for i in range(nlon):
            var b0 = (L * nlat) * nlon + i
            po[b0] = (pf[b0 + nlon] - pf[b0]) * inv1
            for j in range(1, nlat - 1):
                var b = (L * nlat + j) * nlon + i
                po[b] = (pf[b + nlon] - pf[b - nlon]) * inv2
            var bl = (L * nlat + nlat - 1) * nlon + i
            po[bl] = (pf[bl] - pf[bl - nlon]) * inv1
    return out.reshape(f.shape)


def reverse_levels(field: PythonObject) raises -> PythonObject:
    """Reverse leading level axis (legacy: levrev)."""
    var np = Python.import_module("numpy")
    var f = np.ascontiguousarray(field, dtype=np.float64)
    if Int(py=f.ndim) < 1:
        raise Error("reverse_levels needs at least 1-D")
    var flip = Python.evaluate("lambda a: __import__('numpy').flip(a, axis=0).copy()")
    return np.asarray(flip(f), dtype=np.float64)


def dlon_centered(
    field: PythonObject, dlon_rad: PythonObject
) raises -> PythonObject:
    """Longitude derivative with uniform ``Δλ``, periodic (legacy: ggdlon simple).

    Trailing ``(..., nlat, nlon)``. Does **not** apply ``1/cos(φ)`` map-scale.
    """
    var np = Python.import_module("numpy")
    var f = np.ascontiguousarray(field, dtype=np.float64)
    if Int(py=f.ndim) < 2:
        raise Error("dlon_centered needs at least (nlat, nlon)")
    var dlam = Float64(py=dlon_rad)
    if dlam == 0.0:
        raise Error("dlon_centered: dlon_rad must be nonzero")
    var rolled = Python.evaluate(
        "lambda a, d: ("
        "(__import__('numpy').roll(a, -1, axis=-1) - __import__('numpy').roll(a, 1, axis=-1))"
        " / (2.0 * d))"
    )
    return np.asarray(rolled(f, dlam), dtype=np.float64)


comptime BETA_PHMAX: Float64 = 1013.0


def pressure_half_levels(pr: PythonObject) raises -> PythonObject:
    """Half-level pressures from full levels (legacy: beta PH setup).

    Assumes pressure increases with index (surfaceward). Returns length ``nlev+1``
    with ``PH[0]=PR[0]/2``, midpoints, and ``PH[nlev]=1013``.
    """
    var np = Python.import_module("numpy")
    var p = np.ascontiguousarray(np.ravel(pr), dtype=np.float64)
    var nlev = Int(py=p.size)
    if nlev < 1:
        raise Error("pressure_half_levels: empty levels")
    var ph = np.empty(nlev + 1, dtype=np.float64)
    var pp = ptr_f64(p)
    var po = ptr_f64(ph)
    po[0] = pp[0] * 0.5
    for L in range(1, nlev):
        po[L] = 0.5 * (pp[L] + pp[L - 1])
    po[nlev] = BETA_PHMAX
    return ph


def pressure_beta(ps: PythonObject, pr: PythonObject) raises -> PythonObject:
    """β(ps, level) for increasing pressure levels (legacy: beta).

    ``ps`` is surface pressure ``(...,)``; ``pr`` full-level pressures (mb).
    Returns ``(nlev, ...)`` matching ``ps`` trailing shape. β may exceed 1
    in the lowest layer when ``ps > 1013``.
    """
    var np = Python.import_module("numpy")
    var ps_a = np.ascontiguousarray(ps, dtype=np.float64)
    var ph = pressure_half_levels(pr)
    var nlev = Int(py=ph.size) - 1
    var n = Int(py=ps_a.size)
    var out = np.empty(nlev * n, dtype=np.float64)
    var pps = ptr_f64(ps_a)
    var pph = ptr_f64(ph)
    var po = ptr_f64(out)
    var bot = nlev - 1
    for L in range(nlev):
        var ph_lo = pph[L]
        var ph_hi = pph[L + 1]
        var denom = ph_hi - ph_lo
        for i in range(n):
            var psv = pps[i]
            var bet: Float64
            if psv < ph_hi and psv > ph_lo:
                bet = (psv - ph_lo) / denom
            elif psv < ph_lo:
                bet = 0.0
            else:
                bet = 1.0
            if L == bot and psv > pph[nlev]:
                bet = (psv - ph_lo) / (pph[nlev] - ph_lo)
            po[L * n + i] = bet
    var helper = Python.evaluate(
        "lambda a, nlev, ps: a.reshape((nlev,) + tuple(ps.shape))"
    )
    return helper(out, nlev, ps_a)


def pressure_delhat(ps: PythonObject, pr: PythonObject) raises -> PythonObject:
    """δ̂ = 1 where ``ps >= pr[L]`` else 0 (legacy: delhat).

    ``ps`` surface pressure; ``pr`` full-level pressures. Returns ``(nlev, ...)``.
    """
    var np = Python.import_module("numpy")
    var ps_a = np.ascontiguousarray(ps, dtype=np.float64)
    var p = np.ascontiguousarray(np.ravel(pr), dtype=np.float64)
    var nlev = Int(py=p.size)
    var n = Int(py=ps_a.size)
    if nlev < 1:
        raise Error("pressure_delhat: empty levels")
    var out = np.empty(nlev * n, dtype=np.float64)
    var pps = ptr_f64(ps_a)
    var pp = ptr_f64(p)
    var po = ptr_f64(out)
    for L in range(nlev):
        var prl = pp[L]
        for i in range(n):
            if pps[i] < prl:
                po[L * n + i] = 0.0
            else:
                po[L * n + i] = 1.0
    var helper = Python.evaluate(
        "lambda a, nlev, ps: a.reshape((nlev,) + tuple(ps.shape))"
    )
    return helper(out, nlev, ps_a)


def flat_boundary(
    field: PythonObject,
    n_west: PythonObject,
    n_east: PythonObject,
    n_south: PythonObject,
    n_north: PythonObject,
) raises -> PythonObject:
    """Flatten lateral boundaries normal to the edge (legacy: flat)."""
    var helper = Python.import_module("boreal.stat.rdiag._geom_fill")
    return helper.flat_boundary_np(field, n_west, n_east, n_south, n_north)


def oilfill(
    field: PythonObject,
    mask: PythonObject,
    radius: PythonObject,
    periodic_lon: PythonObject,
) raises -> PythonObject:
    """Fill missing points from neighbors (legacy: oilfill kernel)."""
    var helper = Python.import_module("boreal.stat.rdiag._geom_fill")
    return helper.oilfill_np(field, mask, radius, periodic_lon)

