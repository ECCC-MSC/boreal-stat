"""Spectral coefficient kernels (legacy spamp / spreim / spgdev / spnegm / …).

Packed layout matches classic SPEC: flat float64 pairs ``(re, im)`` of length
``2 * LA``. Triangular truncation (``KTR=2``, global ``KIND=0``) uses the same
row indexing as ``DIMGT2``: for m = 0..LM-1 the row has ``LR - m`` complex
words with total wavenumber ``n = m .. LR-1``.
"""
from std.python import Python, PythonObject
from std.math import sqrt, exp
from std.algorithm import vectorize
from std.sys.info import simd_width_of, num_physical_cores
from max.algorithm import parallelize
from cmcstat_kernel_parts.core import ensure_float64_contig, empty_like_f64, ptr_f64, numpy_size

comptime W = simd_width_of[DType.float64]()


def _even_size(n: Int) raises:
    if n < 2 or n % 2 != 0:
        raise Error("spectral packed array size must be even (>= 2)")


def _triangular_la(lr: Int, lm: Int) raises -> Int:
    """Number of complex coefficients for triangular truncation (KIND=0)."""
    if lr < 1 or lm < 1 or lr < lm:
        raise Error("spectral: need lr >= lm >= 1")
    # LA = sum_{m=0}^{lm-1} (lr - m) = lm*lr - lm*(lm-1)/2
    return lm * lr - lm * (lm - 1) // 2


def _row_base_complex(lr: Int, m: Int) -> Int:
    """0-based complex-word index of first coeff in row ``m`` (triangular)."""
    # LSR(1, m+1) - 1 in Fortran 1-based terms.
    # Row lengths: lr, lr-1, ..., so offset = m*lr - m*(m-1)/2
    return m * lr - m * (m - 1) // 2


def spectral_amplitude(a: PythonObject) raises -> PythonObject:
    """``|z|`` into real slot, imag → 0 (legacy: spamp)."""
    var aa = ensure_float64_contig(a)
    var n = numpy_size(aa)
    _even_size(n)
    var out = empty_like_f64(aa)
    var pa = ptr_f64(aa)
    var po = ptr_f64(out)
    var i = 0
    while i < n:
        var re = pa[i]
        var im = pa[i + 1]
        po[i] = sqrt(re * re + im * im)
        po[i + 1] = 0.0
        i += 2
    return out


def spectral_separate_reim(a: PythonObject) raises -> PythonObject:
    """Split packed ``X`` into ``Y=Re(X)``, ``Z=Im(X)`` as stacked ``(2, n)``.

    Each output row is packed ``(val, 0, val, 0, …)`` (legacy: spreim).
    """
    var np = Python.import_module("numpy")
    var aa = ensure_float64_contig(a)
    var n = numpy_size(aa)
    _even_size(n)
    var out = np.empty(2 * n, dtype=np.float64)
    var pa = ptr_f64(aa)
    var po = ptr_f64(out)
    var i = 0
    while i < n:
        po[i] = pa[i]
        po[i + 1] = 0.0
        po[n + i] = pa[i + 1]
        po[n + i + 1] = 0.0
        i += 2
    return out.reshape(2, n)


def spectral_zero_mean(a: PythonObject) raises -> PythonObject:
    """Zero spectral mean ``F(1)`` (legacy: spgdev)."""
    var aa = ensure_float64_contig(a)
    var n = numpy_size(aa)
    _even_size(n)
    var out = empty_like_f64(aa)
    var pa = ptr_f64(aa)
    var po = ptr_f64(out)
    for i in range(n):
        po[i] = pa[i]
    po[0] = 0.0
    return out


def spectral_neg_m(
    a: PythonObject, lr_obj: PythonObject, lm_obj: PythonObject
) raises -> PythonObject:
    """Multiply by ``(-1)^m`` and conjugate per m-column (legacy: spnegm)."""
    var lr = Int(py=lr_obj)
    var lm = Int(py=lm_obj)
    var aa = ensure_float64_contig(a)
    var n = numpy_size(aa)
    _even_size(n)
    var la = _triangular_la(lr, lm)
    if n != 2 * la:
        raise Error("spectral_neg_m: packed size != 2*LA for given lr,lm")
    var out = empty_like_f64(aa)
    var pa = ptr_f64(aa)
    var po = ptr_f64(out)
    for i in range(n):
        po[i] = pa[i]
    var sign = -1.0
    for m in range(lm):
        sign = -sign
        var base_c = _row_base_complex(lr, m)
        var n_row = lr - m
        for j in range(n_row):
            var idx = 2 * (base_c + j)
            po[idx] = sign * pa[idx]
            po[idx + 1] = -sign * pa[idx + 1]
    return out


def spectral_calpha(lr_obj: PythonObject, lm_obj: PythonObject) raises -> PythonObject:
    """Packed ``cmplx(n*(n+1), 0)`` for each coeff (legacy: spcalpa / CALPHA)."""
    var lr = Int(py=lr_obj)
    var lm = Int(py=lm_obj)
    var np = Python.import_module("numpy")
    var la = _triangular_la(lr, lm)
    var out = np.zeros(2 * la, dtype=np.float64)
    var po = ptr_f64(out)
    for m in range(lm):
        var base_c = _row_base_complex(lr, m)
        var n_row = lr - m
        for j in range(n_row):
            var nn = m + j
            var idx = 2 * (base_c + j)
            po[idx] = Float64(nn * (nn + 1))
            po[idx + 1] = 0.0
    return out


def spectral_laplacian(
    a: PythonObject,
    lr_obj: PythonObject,
    lm_obj: PythonObject,
    earth_radius_obj: PythonObject,
) raises -> PythonObject:
    """``F *= -n(n+1)/a²`` (legacy: spdlsq)."""
    var lr = Int(py=lr_obj)
    var lm = Int(py=lm_obj)
    var earth_radius = Float64(py=earth_radius_obj)
    var aa = ensure_float64_contig(a)
    var n = numpy_size(aa)
    _even_size(n)
    var la = _triangular_la(lr, lm)
    if n != 2 * la:
        raise Error("spectral_laplacian: packed size != 2*LA for given lr,lm")
    var asq = earth_radius * earth_radius
    var out = empty_like_f64(aa)
    var pa = ptr_f64(aa)
    var po = ptr_f64(out)
    for m in range(lm):
        var base_c = _row_base_complex(lr, m)
        var n_row = lr - m
        for j in range(n_row):
            var nn = m + j
            var fac = -Float64(nn * (nn + 1)) / asq
            var idx = 2 * (base_c + j)
            po[idx] = fac * pa[idx]
            po[idx + 1] = fac * pa[idx + 1]
    return out


def spectral_inv_laplacian(
    a: PythonObject,
    lr_obj: PythonObject,
    lm_obj: PythonObject,
    a_squared_obj: PythonObject,
) raises -> PythonObject:
    """``F *= a² / (n(n+1))``; mean → 0 (legacy: splinv).

    Classic uses ``CONST = 4.059244E+13`` (≈ earth radius squared).
    """
    var lr = Int(py=lr_obj)
    var lm = Int(py=lm_obj)
    var a_squared = Float64(py=a_squared_obj)
    var aa = ensure_float64_contig(a)
    var n = numpy_size(aa)
    _even_size(n)
    var la = _triangular_la(lr, lm)
    if n != 2 * la:
        raise Error("spectral_inv_laplacian: packed size != 2*LA")
    var out = empty_like_f64(aa)
    var pa = ptr_f64(aa)
    var po = ptr_f64(out)
    for m in range(lm):
        var base_c = _row_base_complex(lr, m)
        var n_row = lr - m
        for j in range(n_row):
            var nn = m + j
            var idx = 2 * (base_c + j)
            if nn == 0:
                po[idx] = 0.0
                po[idx + 1] = 0.0
            else:
                var fac = a_squared / Float64(nn * (nn + 1))
                po[idx] = fac * pa[idx]
                po[idx + 1] = fac * pa[idx + 1]
    return out


def spectral_sum_over_m(
    a: PythonObject, lr_obj: PythonObject, lm_obj: PythonObject
) raises -> PythonObject:
    """Sum complex coeffs over ``m`` → packed length ``2*LR`` (legacy: SPECTRA KD≠2 / spcsum N).

    Output index ``n`` (0-based) holds ``Σ_m F(n,m)`` as ``(re, im)``.
    """
    var lr = Int(py=lr_obj)
    var lm = Int(py=lm_obj)
    var np = Python.import_module("numpy")
    var aa = ensure_float64_contig(a)
    var n = numpy_size(aa)
    _even_size(n)
    var la = _triangular_la(lr, lm)
    if n != 2 * la:
        raise Error("spectral_sum_over_m: packed size != 2*LA")
    var out = np.zeros(2 * lr, dtype=np.float64)
    var pa = ptr_f64(aa)
    var po = ptr_f64(out)
    for m in range(lm):
        var base_c = _row_base_complex(lr, m)
        var n_row = lr - m
        for j in range(n_row):
            var nn = m + j
            var idx = 2 * (base_c + j)
            var o = 2 * nn
            po[o] = po[o] + pa[idx]
            po[o + 1] = po[o + 1] + pa[idx + 1]
    return out


def spectral_sum_over_n(
    a: PythonObject, lr_obj: PythonObject, lm_obj: PythonObject
) raises -> PythonObject:
    """Sum complex coeffs over ``n`` → packed length ``2*LM`` (legacy: SPECTRA KD=2 / spcsum M)."""
    var lr = Int(py=lr_obj)
    var lm = Int(py=lm_obj)
    var np = Python.import_module("numpy")
    var aa = ensure_float64_contig(a)
    var n = numpy_size(aa)
    _even_size(n)
    var la = _triangular_la(lr, lm)
    if n != 2 * la:
        raise Error("spectral_sum_over_n: packed size != 2*LA")
    var out = np.zeros(2 * lm, dtype=np.float64)
    var pa = ptr_f64(aa)
    var po = ptr_f64(out)
    for m in range(lm):
        var base_c = _row_base_complex(lr, m)
        var n_row = lr - m
        var o = 2 * m
        for j in range(n_row):
            var idx = 2 * (base_c + j)
            po[o] = po[o] + pa[idx]
            po[o + 1] = po[o + 1] + pa[idx + 1]
    return out


def spectral_density_product(
    a: PythonObject, b: PythonObject, lr_obj: PythonObject, lm_obj: PythonObject
) raises -> PythonObject:
    """Per-coeff contribution to global mean of product (legacy: spcdns).

    ``out = a * conj(b)`` as complex; then m=0 row real parts × ½.
    """
    var lr = Int(py=lr_obj)
    var lm = Int(py=lm_obj)
    var aa = ensure_float64_contig(a)
    var bb = ensure_float64_contig(b)
    var n = numpy_size(aa)
    if n != numpy_size(bb):
        raise Error("spectral_density_product: size mismatch")
    _even_size(n)
    var la = _triangular_la(lr, lm)
    if n != 2 * la:
        raise Error("spectral_density_product: packed size != 2*LA")
    var out = empty_like_f64(aa)
    var pa = ptr_f64(aa)
    var pb = ptr_f64(bb)
    var po = ptr_f64(out)
    var i = 0
    while i < n:
        var ar = pa[i]
        var ai = pa[i + 1]
        var br = pb[i]
        var bi = pb[i + 1]
        # a * conj(b)
        po[i] = ar * br + ai * bi
        po[i + 1] = ai * br - ar * bi
        i += 2
    # Half-weight m=0 row real parts only (classic spcdns)
    for j in range(lr):
        po[2 * j] = 0.5 * po[2 * j]
    return out


def spectral_power_by_degree(
    a: PythonObject, lr_obj: PythonObject, lm_obj: PythonObject
) raises -> PythonObject:
    """Degree power ``E(n) = Σ_m |F(n,m)|²`` with m=0 × ½ (spcsum / harmon convention).

    Returns real float64 length ``LR`` (n = 0 .. LR-1).
    """
    var lr = Int(py=lr_obj)
    var lm = Int(py=lm_obj)
    var np = Python.import_module("numpy")
    var aa = ensure_float64_contig(a)
    var n = numpy_size(aa)
    _even_size(n)
    var la = _triangular_la(lr, lm)
    if n != 2 * la:
        raise Error("spectral_power_by_degree: packed size != 2*LA")
    var out = np.zeros(lr, dtype=np.float64)
    var pa = ptr_f64(aa)
    var po = ptr_f64(out)
    for m in range(lm):
        var base_c = _row_base_complex(lr, m)
        var n_row = lr - m
        var w = 0.5 if m == 0 else 1.0
        for j in range(n_row):
            var nn = m + j
            var idx = 2 * (base_c + j)
            var re = pa[idx]
            var im = pa[idx + 1]
            po[nn] = po[nn] + w * (re * re + im * im)
    return out


def spectral_reduce_resolution(
    a: PythonObject,
    lr_in_obj: PythonObject,
    lm_in_obj: PythonObject,
    lr_out_obj: PythonObject,
    lm_out_obj: PythonObject,
) raises -> PythonObject:
    """Extract lower triangular truncation (legacy: spresol, KIND=0 / KTR=2).

    Copies leading ``(lr_out - m)`` complex coeffs of each row ``m < lm_out``
    from the input packed field. Requires ``lm_out ≤ lm_in`` and
    ``lr_out ≤ lr_in``.
    """
    var lr_in = Int(py=lr_in_obj)
    var lm_in = Int(py=lm_in_obj)
    var lr_out = Int(py=lr_out_obj)
    var lm_out = Int(py=lm_out_obj)
    if lm_out > lm_in or lr_out > lr_in:
        raise Error("spectral_reduce_resolution: output truncation exceeds input")
    var aa = ensure_float64_contig(a)
    var n = numpy_size(aa)
    _even_size(n)
    var la_in = _triangular_la(lr_in, lm_in)
    if n != 2 * la_in:
        raise Error("spectral_reduce_resolution: packed size != 2*LA_in")
    # Per-row length check (rhomboidal-safe; triangular reduces to lr_out ≤ lr_in)
    for m in range(lm_out):
        if (lr_out - m) > (lr_in - m):
            raise Error("spectral_reduce_resolution: insufficient row length")
    var np = Python.import_module("numpy")
    var la_out = _triangular_la(lr_out, lm_out)
    var out = np.zeros(2 * la_out, dtype=np.float64)
    var pa = ptr_f64(aa)
    var po = ptr_f64(out)
    for m in range(lm_out):
        var base_in = _row_base_complex(lr_in, m)
        var base_out = _row_base_complex(lr_out, m)
        var n_row = lr_out - m
        for j in range(n_row):
            var ii = 2 * (base_in + j)
            var oo = 2 * (base_out + j)
            po[oo] = pa[ii]
            po[oo + 1] = pa[ii + 1]
    return out


def spectral_smooth(
    a: PythonObject,
    lr_obj: PythonObject,
    lm_obj: PythonObject,
    n0_obj: PythonObject,
    r_obj: PythonObject,
) raises -> PythonObject:
    """Sardeshmukh–Hoskins spectral smoother (legacy: spsmoo).

    ``F *= exp(-(n(n+1)/(N0*(N0+1)))^R)``; mean (n=0) unchanged (factor 1).
    If ``N0 ≤ 0``, classic default ``N0 = LR - 1``. If ``R == 0``, default ``R = 2``.
    """
    var lr = Int(py=lr_obj)
    var lm = Int(py=lm_obj)
    var n0 = Int(py=n0_obj)
    var r = Float64(py=r_obj)
    if r < 0.0:
        raise Error("spectral_smooth: R cannot be negative")
    if r == 0.0:
        r = 2.0
    if n0 <= 0:
        n0 = lr - 1
    if n0 < 1:
        raise Error("spectral_smooth: need N0 >= 1")
    var aa = ensure_float64_contig(a)
    var n = numpy_size(aa)
    _even_size(n)
    var la = _triangular_la(lr, lm)
    if n != 2 * la:
        raise Error("spectral_smooth: packed size != 2*LA")
    var denom = Float64(n0 * (n0 + 1))
    var out = empty_like_f64(aa)
    var pa = ptr_f64(aa)
    var po = ptr_f64(out)
    for m in range(lm):
        var base_c = _row_base_complex(lr, m)
        var n_row = lr - m
        for j in range(n_row):
            var nn = m + j
            var idx = 2 * (base_c + j)
            var fac: Float64
            if nn == 0:
                fac = 1.0
            else:
                var const = Float64(nn * (nn + 1)) / denom
                fac = exp(-(const**r))
            po[idx] = fac * pa[idx]
            po[idx + 1] = fac * pa[idx + 1]
    return out


def _row_base_alp(lr: Int, m: Int) -> Int:
    """0-based complex index of ALP/spdlat row ``m`` (LSR(2,*) triangular).

    Row lengths are ``lr+1, lr, …`` i.e. one extra degree vs SPEC ``LSR(1,*)``.
    """
    return m * (lr + 1) - m * (m - 1) // 2


def spectral_dlon(
    a: PythonObject, lr_obj: PythonObject, lm_obj: PythonObject
) raises -> PythonObject:
    """Longitude derivative: ``F *= i·m`` (legacy: spdlon).

    ``(re, im) → (-m·im, m·re)``; m=0 row → 0.
    """
    var lr = Int(py=lr_obj)
    var lm = Int(py=lm_obj)
    var aa = ensure_float64_contig(a)
    var n = numpy_size(aa)
    _even_size(n)
    var la = _triangular_la(lr, lm)
    if n != 2 * la:
        raise Error("spectral_dlon: packed size != 2*LA")
    var out = empty_like_f64(aa)
    var pa = ptr_f64(aa)
    var po = ptr_f64(out)
    for m in range(lm):
        var base_c = _row_base_complex(lr, m)
        var n_row = lr - m
        var mf = Float64(m)
        for j in range(n_row):
            var idx = 2 * (base_c + j)
            var re = pa[idx]
            var im = pa[idx + 1]
            po[idx] = -mf * im
            po[idx + 1] = mf * re
    return out


def spectral_zonal_dev(
    a: PythonObject, lr_obj: PythonObject, lm_obj: PythonObject
) raises -> PythonObject:
    """Zero m=0 spectral row (legacy: spzdev)."""
    var lr = Int(py=lr_obj)
    var lm = Int(py=lm_obj)
    var aa = ensure_float64_contig(a)
    var n = numpy_size(aa)
    _even_size(n)
    var la = _triangular_la(lr, lm)
    if n != 2 * la:
        raise Error("spectral_zonal_dev: packed size != 2*LA")
    var out = empty_like_f64(aa)
    var pa = ptr_f64(aa)
    var po = ptr_f64(out)
    for i in range(n):
        po[i] = pa[i]
    var n0 = 2 * lr
    for i in range(n0):
        po[i] = 0.0
    return out


def spectral_dlat(
    a: PythonObject, lr_obj: PythonObject, lm_obj: PythonObject
) raises -> PythonObject:
    """``cos(φ)·∂/∂φ`` via Kubota recurrence (legacy: spdlat).

    Output triangular truncation has ``LR_out = LR + 1`` (same ``LM``);
    packed length ``2*(LA_in + LM)``.

    Layout in one buffer: ``[EPSILON | SPEC_in | SPEC_out]`` — single
    ``ptr_f64`` (multi-base NumPy pointers heap-corrupt at large truncations).

    Rows ``m = 0..LM-1`` are independent → ``max.algorithm.parallelize``.
    """
    var lr = Int(py=lr_obj)
    var lm = Int(py=lm_obj)
    var np = Python.import_module("numpy")
    var aa = ensure_float64_contig(a)
    var n = numpy_size(aa)
    _even_size(n)
    var la_in = _triangular_la(lr, lm)
    if n != 2 * la_in:
        raise Error("spectral_dlat: packed size != 2*LA")
    var la_out = la_in + lm
    var c_n = la_out
    var a_off = c_n
    var o_off = a_off + n
    var total = o_off + 2 * la_out
    var joined = np.zeros(total, dtype=np.float64)
    # Copy input SPEC into middle of packed buffer (NumPy slice assign).
    joined[a_off : a_off + n] = aa
    var p = ptr_f64(joined)
    var nwork = num_physical_cores()

    def fill_eps(m: Int) {mut p, imm lr}:
        var ms = m
        var kl = _row_base_alp(lr, m)
        var n_row = (lr + 1) - m
        var k1 = 1 if m == 0 else 0
        for k_off in range(k1, n_row):
            var ns = ms + k_off
            var nsf = Float64(ns)
            var msf = Float64(ms)
            var fnum = nsf * nsf - msf * msf
            var fden = 4.0 * nsf * nsf - 1.0
            p[kl + k_off] = sqrt(fnum / fden)

    parallelize(fill_eps, lm, nwork)

    def row_work(m: Int) {mut p, imm lr, imm a_off, imm o_off, imm la_out}:
        var nma = _row_base_complex(lr, m)
        var nmb = _row_base_alp(lr, m)
        var ns = Float64(m)
        var n_row_in = lr - m

        if n_row_in >= 2:
            var fac = (ns + 2.0) * p[nmb + 1]
            var ii = a_off + 2 * (nma + 1)
            var oo = o_off + 2 * nmb
            p[oo] = fac * p[ii]
            p[oo + 1] = fac * p[ii + 1]
        else:
            p[o_off + 2 * nmb] = 0.0
            p[o_off + 2 * nmb + 1] = 0.0

        var n_mid = 2
        while n_mid < n_row_in:
            ns = ns + 1.0
            nma = nma + 1
            nmb = nmb + 1
            var c0 = p[nmb]
            var c1 = p[nmb + 1]
            var a_m1 = a_off + 2 * (nma - 1)
            var a_p1 = a_off + 2 * (nma + 1)
            var oo = o_off + 2 * nmb
            p[oo] = -(ns - 1.0) * c0 * p[a_m1] + (ns + 2.0) * c1 * p[a_p1]
            p[oo + 1] = (
                -(ns - 1.0) * c0 * p[a_m1 + 1] + (ns + 2.0) * c1 * p[a_p1 + 1]
            )
            n_mid += 1

        ns = ns + 1.0
        nma = nma + 1
        nmb = nmb + 1
        var c_top = p[nmb]
        var a_tm1 = a_off + 2 * (nma - 1)
        var oo_t = o_off + 2 * nmb
        p[oo_t] = -(ns - 1.0) * c_top * p[a_tm1]
        p[oo_t + 1] = -(ns - 1.0) * c_top * p[a_tm1 + 1]

        if nmb < la_out - 1:
            nmb = nmb + 1
            var c2 = p[nmb]
            var aa_i = a_off + 2 * nma
            var oo2 = o_off + 2 * nmb
            p[oo2] = -ns * c2 * p[aa_i]
            p[oo2 + 1] = -ns * c2 * p[aa_i + 1]

    parallelize(row_work, lm, nwork)

    return np.asarray(joined[o_off : o_off + 2 * la_out], dtype=np.float64)


def spectral_scale(
    a: PythonObject, factor_obj: PythonObject
) raises -> PythonObject:
    """Multiply packed SPEC by a real scalar (legacy: spzxmlt per-level factor)."""
    var factor = Float64(py=factor_obj)
    var aa = ensure_float64_contig(a)
    var n = numpy_size(aa)
    _even_size(n)
    var out = empty_like_f64(aa)
    var pa = ptr_f64(aa)
    var po = ptr_f64(out)

    def body[w: Int](i: Int) {imm pa, mut po, imm factor}:
        po.unsafe_store(i, pa.unsafe_load[width=w](i) * factor)

    vectorize[W](n, body)
    return out


def spectral_leith(
    lr_obj: PythonObject,
    lm_obj: PythonObject,
    nstar_obj: PythonObject,
    eta3_obj: PythonObject,
    retain_neg_obj: PythonObject,
) raises -> PythonObject:
    """Leith dissipation coefficients as packed SPEC (legacy: spldiss).

    Overwrites / builds ``cmplx(L(n), 0)`` per triangular coeff (input field
    values are unused — classic only needs LRLMT).

    ``retain_neg == 0`` → incomplete LEITH (``TEST=0``): zero for
    ``n ≤ NKNOT`` with ``NKNOT = nint(0.55·NSTAR)``, else
    ``4·ETA3·((n-NKNOT)/NSTAR)²``.

    ``retain_neg != 0`` → full ELEITH piecewise in ``x = n/NSTAR``.
    """
    var lr = Int(py=lr_obj)
    var lm = Int(py=lm_obj)
    var nstar = Int(py=nstar_obj)
    var eta3 = Float64(py=eta3_obj)
    var retain_neg = Int(py=retain_neg_obj)
    if nstar < 1:
        raise Error("spectral_leith: need NSTAR >= 1")
    var np = Python.import_module("numpy")
    var la = _triangular_la(lr, lm)
    var out = np.zeros(2 * la, dtype=np.float64)
    var po = ptr_f64(out)
    var nknot = Int(0.55 * Float64(nstar) + 0.5)
    var nstar_f = Float64(nstar)
    for m in range(lm):
        var base_c = _row_base_complex(lr, m)
        var n_row = lr - m
        for j in range(n_row):
            var nn = m + j
            var fac: Float64
            if retain_neg == 0:
                if nn <= nknot:
                    fac = 0.0
                else:
                    var t = Float64(nn - nknot) / nstar_f
                    fac = 4.0 * eta3 * (t * t)
            else:
                var x = Float64(nn) / nstar_f
                var f: Float64
                if x <= 0.15:
                    f = 0.0
                elif x <= 0.33:
                    f = -0.2 * (x - 0.15)
                elif x <= 0.65:
                    var u = x - 0.38
                    f = 1.1 * (u * u) - 0.04
                else:
                    var v = x - 0.55
                    f = 4.0 * (v * v)
                fac = f * eta3
            var idx = 2 * (base_c + j)
            po[idx] = fac
            po[idx + 1] = 0.0
    return out
