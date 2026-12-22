"""Elementwise arithmetic kernels (legacy addf / xlin / unary family)."""
from std.python import Python, PythonObject
from std.algorithm import vectorize
from std.sys.info import simd_width_of
from std.math import abs, exp, log, sqrt, cos, sin
from cmcstat_kernel_parts.core import ensure_float64_contig, empty_like_f64, ptr_f64, numpy_size

comptime W = simd_width_of[DType.float64]()


def add(a: PythonObject, b: PythonObject) raises -> PythonObject:
    """Elementwise a + b (legacy: add / addf)."""
    var aa = ensure_float64_contig(a)
    var bb = ensure_float64_contig(b)
    var n = numpy_size(aa)
    if n != numpy_size(bb):
        raise Error("array size mismatch")
    var out = empty_like_f64(aa)
    var pa = ptr_f64(aa)
    var pb = ptr_f64(bb)
    var po = ptr_f64(out)

    def body[w: Int](i: Int) {imm pa, imm pb, mut po}:
        po.unsafe_store(i, pa.unsafe_load[width=w](i) + pb.unsafe_load[width=w](i))

    vectorize[W](n, body)
    return out


def subtract(a: PythonObject, b: PythonObject) raises -> PythonObject:
    """Elementwise a - b (legacy: sub / subf)."""
    var aa = ensure_float64_contig(a)
    var bb = ensure_float64_contig(b)
    var n = numpy_size(aa)
    if n != numpy_size(bb):
        raise Error("array size mismatch")
    var out = empty_like_f64(aa)
    var pa = ptr_f64(aa)
    var pb = ptr_f64(bb)
    var po = ptr_f64(out)

    def body[w: Int](i: Int) {imm pa, imm pb, mut po}:
        po.unsafe_store(i, pa.unsafe_load[width=w](i) - pb.unsafe_load[width=w](i))

    vectorize[W](n, body)
    return out


def multiply(a: PythonObject, b: PythonObject) raises -> PythonObject:
    """Elementwise a * b (legacy: mlt / mltf)."""
    var aa = ensure_float64_contig(a)
    var bb = ensure_float64_contig(b)
    var n = numpy_size(aa)
    if n != numpy_size(bb):
        raise Error("array size mismatch")
    var out = empty_like_f64(aa)
    var pa = ptr_f64(aa)
    var pb = ptr_f64(bb)
    var po = ptr_f64(out)

    def body[w: Int](i: Int) {imm pa, imm pb, mut po}:
        po.unsafe_store(i, pa.unsafe_load[width=w](i) * pb.unsafe_load[width=w](i))

    vectorize[W](n, body)
    return out


def divide(a: PythonObject, b: PythonObject) raises -> PythonObject:
    """Elementwise a / b with x/0 -> 0 (legacy: div / divf)."""
    var aa = ensure_float64_contig(a)
    var bb = ensure_float64_contig(b)
    var n = numpy_size(aa)
    if n != numpy_size(bb):
        raise Error("array size mismatch")
    var out = empty_like_f64(aa)
    var pa = ptr_f64(aa)
    var pb = ptr_f64(bb)
    var po = ptr_f64(out)

    for i in range(n):
        var denom = pb[i]
        if denom == 0.0:
            po[i] = 0.0
        else:
            po[i] = pa[i] / denom
    return out


def linear(
    a: PythonObject, scale: PythonObject, offset: PythonObject
) raises -> PythonObject:
    """Y = scale * X + offset (legacy: xlin)."""
    var aa = ensure_float64_contig(a)
    var s = Float64(py=scale)
    var o = Float64(py=offset)
    var n = numpy_size(aa)
    var out = empty_like_f64(aa)
    var pa = ptr_f64(aa)
    var po = ptr_f64(out)

    def body[w: Int](i: Int) {imm pa, mut po, imm s, imm o}:
        var x = pa.unsafe_load[width=w](i)
        po.unsafe_store(i, x * SIMD[DType.float64, w](s) + SIMD[DType.float64, w](o))

    vectorize[W](n, body)
    return out


def linear_combine(
    a: PythonObject,
    b: PythonObject,
    ca: PythonObject,
    cb: PythonObject,
    cc: PythonObject,
) raises -> PythonObject:
    """Z = ca*X + cb*Y + cc (legacy: xylin)."""
    var aa = ensure_float64_contig(a)
    var bb = ensure_float64_contig(b)
    var n = numpy_size(aa)
    if n != numpy_size(bb):
        raise Error("array size mismatch")
    var out = empty_like_f64(aa)
    var pa = ptr_f64(aa)
    var pb = ptr_f64(bb)
    var po = ptr_f64(out)
    var fa = Float64(py=ca)
    var fb = Float64(py=cb)
    var fc = Float64(py=cc)

    def body[w: Int](i: Int) {imm pa, imm pb, mut po, imm fa, imm fb, imm fc}:
        var xa = pa.unsafe_load[width=w](i)
        var xb = pb.unsafe_load[width=w](i)
        po.unsafe_store(
            i,
            xa * SIMD[DType.float64, w](fa)
            + xb * SIMD[DType.float64, w](fb)
            + SIMD[DType.float64, w](fc),
        )

    vectorize[W](n, body)
    return out


def power(a: PythonObject, expv: PythonObject) raises -> PythonObject:
    """Elementwise a ** exp (legacy: fpow)."""
    var aa = ensure_float64_contig(a)
    var e = Float64(py=expv)
    var n = numpy_size(aa)
    var out = empty_like_f64(aa)
    var pa = ptr_f64(aa)
    var po = ptr_f64(out)
    for i in range(n):
        po[i] = pa[i] ** e
    return out


def exp_field(a: PythonObject) raises -> PythonObject:
    """Elementwise exp(a) (legacy: expone)."""
    var aa = ensure_float64_contig(a)
    var n = numpy_size(aa)
    var out = empty_like_f64(aa)
    var pa = ptr_f64(aa)
    var po = ptr_f64(out)
    for i in range(n):
        po[i] = exp(pa[i])
    return out


def log_field(a: PythonObject) raises -> PythonObject:
    """Elementwise ln(a) (legacy: loge)."""
    var aa = ensure_float64_contig(a)
    var n = numpy_size(aa)
    var out = empty_like_f64(aa)
    var pa = ptr_f64(aa)
    var po = ptr_f64(out)
    for i in range(n):
        po[i] = log(pa[i])
    return out


def sqrt_field(a: PythonObject) raises -> PythonObject:
    """Elementwise sqrt(a) (legacy: sqroot)."""
    var aa = ensure_float64_contig(a)
    var n = numpy_size(aa)
    var out = empty_like_f64(aa)
    var pa = ptr_f64(aa)
    var po = ptr_f64(out)

    def body[w: Int](i: Int) {imm pa, mut po}:
        po.unsafe_store(i, sqrt(pa.unsafe_load[width=w](i)))

    vectorize[W](n, body)
    return out


def square(a: PythonObject) raises -> PythonObject:
    """Elementwise a*a (legacy: square)."""
    var aa = ensure_float64_contig(a)
    var n = numpy_size(aa)
    var out = empty_like_f64(aa)
    var pa = ptr_f64(aa)
    var po = ptr_f64(out)

    def body[w: Int](i: Int) {imm pa, mut po}:
        var x = pa.unsafe_load[width=w](i)
        po.unsafe_store(i, x * x)

    vectorize[W](n, body)
    return out


def cos_field(a: PythonObject) raises -> PythonObject:
    """Elementwise cos(a) radians (legacy: cos / cosf)."""
    var aa = ensure_float64_contig(a)
    var n = numpy_size(aa)
    var out = empty_like_f64(aa)
    var pa = ptr_f64(aa)
    var po = ptr_f64(out)
    for i in range(n):
        po[i] = cos(pa[i])
    return out


def sin_field(a: PythonObject) raises -> PythonObject:
    """Elementwise sin(a) radians (legacy: sin / sinf)."""
    var aa = ensure_float64_contig(a)
    var n = numpy_size(aa)
    var out = empty_like_f64(aa)
    var pa = ptr_f64(aa)
    var po = ptr_f64(out)
    for i in range(n):
        po[i] = sin(pa[i])
    return out


def kinetic_energy(u: PythonObject, v: PythonObject) raises -> PythonObject:
    """KE = 0.5 * (U^2 + V^2) (legacy: kef / ke)."""
    var uu = ensure_float64_contig(u)
    var vv = ensure_float64_contig(v)
    var n = numpy_size(uu)
    if n != numpy_size(vv):
        raise Error("array size mismatch")
    var out = empty_like_f64(uu)
    var pu = ptr_f64(uu)
    var pv = ptr_f64(vv)
    var po = ptr_f64(out)

    def body[w: Int](i: Int) {imm pu, imm pv, mut po}:
        var uu_v = pu.unsafe_load[width=w](i)
        var vv_v = pv.unsafe_load[width=w](i)
        po.unsafe_store(i, SIMD[DType.float64, w](0.5) * (uu_v * uu_v + vv_v * vv_v))

    vectorize[W](n, body)
    return out


def y_to_x(y: PythonObject, x: PythonObject) raises -> PythonObject:
    """Z = Y ** X elementwise (legacy: ytox)."""
    var yy = ensure_float64_contig(y)
    var xx = ensure_float64_contig(x)
    var n = numpy_size(yy)
    if n != numpy_size(xx):
        raise Error("array size mismatch")
    var out = empty_like_f64(yy)
    var py = ptr_f64(yy)
    var px = ptr_f64(xx)
    var po = ptr_f64(out)
    for i in range(n):
        po[i] = py[i] ** px[i]
    return out


def modulus(a: PythonObject) raises -> PythonObject:
    """Elementwise |a| for real fields (legacy: modulus)."""
    var aa = ensure_float64_contig(a)
    var n = numpy_size(aa)
    var out = empty_like_f64(aa)
    var pa = ptr_f64(aa)
    var po = ptr_f64(out)

    def body[w: Int](i: Int) {imm pa, mut po}:
        po.unsafe_store(i, abs(pa.unsafe_load[width=w](i)))

    vectorize[W](n, body)
    return out


def ps_multiply(multi: PythonObject, surface: PythonObject) raises -> PythonObject:
    """Multiply each level of `multi` by `surface` (legacy: psmlt).

    Layout: multi size = nlev * npts, surface size = npts (C-contiguous).
    """
    var mm = ensure_float64_contig(multi)
    var ss = ensure_float64_contig(surface)
    var npts = numpy_size(ss)
    var n_multi = numpy_size(mm)
    if npts < 1 or n_multi % npts != 0:
        raise Error("ps_multiply: multilevel size must be a positive multiple of surface")
    var nlev = n_multi // npts
    var out = empty_like_f64(mm)
    var pm = ptr_f64(mm)
    var ps = ptr_f64(ss)
    var po = ptr_f64(out)
    for lev in range(nlev):
        var base = lev * npts
        for i in range(npts):
            po[base + i] = pm[base + i] * ps[i]
    return out


def ps_divide(multi: PythonObject, surface: PythonObject) raises -> PythonObject:
    """Divide each level of `multi` by `surface`; x/0 → 0 (legacy: psdiv)."""
    var mm = ensure_float64_contig(multi)
    var ss = ensure_float64_contig(surface)
    var npts = numpy_size(ss)
    var n_multi = numpy_size(mm)
    if npts < 1 or n_multi % npts != 0:
        raise Error("ps_divide: multilevel size must be a positive multiple of surface")
    var nlev = n_multi // npts
    var out = empty_like_f64(mm)
    var pm = ptr_f64(mm)
    var ps = ptr_f64(ss)
    var po = ptr_f64(out)
    for lev in range(nlev):
        var base = lev * npts
        for i in range(npts):
            var denom = ps[i]
            if denom == 0.0:
                po[base + i] = 0.0
            else:
                po[base + i] = pm[base + i] / denom
    return out


def g_add(x: PythonObject, y: PythonObject) raises -> PythonObject:
    """Add Y onto each set of X (legacy: gadd / add2d).

    If sizes match: elementwise. If size(X) = nlev * size(Y): broadcast Y.
    """
    var xx = ensure_float64_contig(x)
    var yy = ensure_float64_contig(y)
    var nx = numpy_size(xx)
    var ny = numpy_size(yy)
    if nx == ny:
        return add(xx, yy)
    if ny < 1 or nx % ny != 0:
        raise Error("g_add: X size must equal Y or be a multiple of Y")
    var nlev = nx // ny
    var out = empty_like_f64(xx)
    var px = ptr_f64(xx)
    var py = ptr_f64(yy)
    var po = ptr_f64(out)
    for lev in range(nlev):
        var base = lev * ny
        for i in range(ny):
            po[base + i] = px[base + i] + py[i]
    return out


def g_multiply(x: PythonObject, y: PythonObject) raises -> PythonObject:
    """Multiply each set of X by Y (legacy: gmlt / mlt2d)."""
    var xx = ensure_float64_contig(x)
    var yy = ensure_float64_contig(y)
    var nx = numpy_size(xx)
    var ny = numpy_size(yy)
    if nx == ny:
        return multiply(xx, yy)
    return ps_multiply(xx, yy)


def g_divide(x: PythonObject, y: PythonObject) raises -> PythonObject:
    """Divide each set of X by Y; x/0 → 0 (legacy: gdiv)."""
    var xx = ensure_float64_contig(x)
    var yy = ensure_float64_contig(y)
    var nx = numpy_size(xx)
    var ny = numpy_size(yy)
    if nx == ny:
        return divide(xx, yy)
    return ps_divide(xx, yy)


# Classic fintern.cdk DELTA = 1/EPS1 - 1
comptime DELTA_VIRT: Float64 = 0.6077686814144
comptime TCDK: Float64 = 273.15


def virtual_temperature(
    t: PythonObject, q: PythonObject, celsius: PythonObject
) raises -> PythonObject:
    """``Tv = T · (1 + Δ·q)`` (legacy: gptavt / FOTVT).

    Temperatures in Kelvin unless ``celsius`` is true (RPN ``TT``→``VT`` path:
    convert to K, apply FOTVT, convert back to °C).
    """
    var np = Python.import_module("numpy")
    var tt = np.ascontiguousarray(t, dtype=np.float64)
    var qq = np.ascontiguousarray(q, dtype=np.float64)
    if Int(py=tt.size) != Int(py=qq.size):
        raise Error("virtual_temperature: T and q size mismatch")
    var use_c = Bool(py=celsius)
    if use_c:
        var tk = tt + TCDK
        var tvk = tk * (1.0 + DELTA_VIRT * qq)
        return np.asarray(tvk - TCDK, dtype=np.float64)
    return np.asarray(tt * (1.0 + DELTA_VIRT * qq), dtype=np.float64)


def temperature_from_virtual(
    tv: PythonObject, q: PythonObject, celsius: PythonObject
) raises -> PythonObject:
    """``T = Tv / (1 + Δ·q)`` (legacy: gpvtat / FOTTV).

    See ``virtual_temperature`` for the ``celsius`` RPN convention.
    """
    var np = Python.import_module("numpy")
    var tt = np.ascontiguousarray(tv, dtype=np.float64)
    var qq = np.ascontiguousarray(q, dtype=np.float64)
    if Int(py=tt.size) != Int(py=qq.size):
        raise Error("temperature_from_virtual: Tv and q size mismatch")
    var use_c = Bool(py=celsius)
    if use_c:
        var tvk = tt + TCDK
        var tk = tvk / (1.0 + DELTA_VIRT * qq)
        return np.asarray(tk - TCDK, dtype=np.float64)
    return np.asarray(tt / (1.0 + DELTA_VIRT * qq), dtype=np.float64)
