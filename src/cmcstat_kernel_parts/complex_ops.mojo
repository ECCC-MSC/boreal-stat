"""Interleaved complex field kernels (legacy cmlt / cdiv / conjmlt / spconj / complex).

Packing matches classic r.diag SPEC/FOUR/CMPL: flat float64 pairs (re, im).
"""
from std.python import Python, PythonObject
from std.math import sqrt
from cmcstat_kernel_parts.core import ensure_float64_contig, empty_like_f64, ptr_f64, numpy_size


def _even_size(n: Int) raises:
    if n < 2 or n % 2 != 0:
        raise Error("complex packed array size must be even (>= 2)")


def complex_multiply(a: PythonObject, b: PythonObject) raises -> PythonObject:
    """Interleaved complex multiply (legacy: cmlt)."""
    var aa = ensure_float64_contig(a)
    var bb = ensure_float64_contig(b)
    var n = numpy_size(aa)
    if n != numpy_size(bb):
        raise Error("array size mismatch")
    _even_size(n)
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
        po[i] = ar * br - ai * bi
        po[i + 1] = ar * bi + ai * br
        i += 2
    return out


def complex_divide(a: PythonObject, b: PythonObject) raises -> PythonObject:
    """Interleaved complex divide; 0/0-denom → 0 (legacy: cdiv)."""
    var aa = ensure_float64_contig(a)
    var bb = ensure_float64_contig(b)
    var n = numpy_size(aa)
    if n != numpy_size(bb):
        raise Error("array size mismatch")
    _even_size(n)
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
        if br == 0.0 and bi == 0.0:
            po[i] = 0.0
            po[i + 1] = 0.0
        else:
            var denom = br * br + bi * bi
            po[i] = (ar * br + ai * bi) / denom
            po[i + 1] = (ai * br - ar * bi) / denom
        i += 2
    return out


def complex_conj_multiply(a: PythonObject, b: PythonObject) raises -> PythonObject:
    """a * conj(b) interleaved (legacy: conjmlt)."""
    var aa = ensure_float64_contig(a)
    var bb = ensure_float64_contig(b)
    var n = numpy_size(aa)
    if n != numpy_size(bb):
        raise Error("array size mismatch")
    _even_size(n)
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
        # a * conj(b) = (ar+iai)(br-ibi)
        po[i] = ar * br + ai * bi
        po[i + 1] = ai * br - ar * bi
        i += 2
    return out


def complex_conjugate(a: PythonObject) raises -> PythonObject:
    """Negate imaginary parts in place of a copy (legacy: spconj)."""
    var aa = ensure_float64_contig(a)
    var n = numpy_size(aa)
    _even_size(n)
    var out = empty_like_f64(aa)
    var pa = ptr_f64(aa)
    var po = ptr_f64(out)
    var i = 0
    while i < n:
        po[i] = pa[i]
        po[i + 1] = -pa[i + 1]
        i += 2
    return out


def complex_modulus(a: PythonObject) raises -> PythonObject:
    """|z| into real slot, imag → 0 (legacy: modulus on SPEC/FOUR/CMPL)."""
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


def complex_pack(real: PythonObject, imag: PythonObject) raises -> PythonObject:
    """Interleave real/imag into packed float64 (legacy: complex join mode)."""
    var np = Python.import_module("numpy")
    var rr = ensure_float64_contig(real)
    var ii = ensure_float64_contig(imag)
    var n = numpy_size(rr)
    if n != numpy_size(ii):
        raise Error("complex_pack: real/imag size mismatch")
    var out = np.empty(n * 2, dtype=np.float64)
    var pr = ptr_f64(rr)
    var pi = ptr_f64(ii)
    var po = ptr_f64(out)
    for k in range(n):
        po[2 * k] = pr[k]
        po[2 * k + 1] = pi[k]
    return out


def complex_unpack(packed: PythonObject) raises -> PythonObject:
    """Split interleaved packed array into (real, imag) as stacked (2, n).

    Returns a (2, n) float64 array: row 0 = real, row 1 = imag.
    """
    var np = Python.import_module("numpy")
    var aa = ensure_float64_contig(packed)
    var n = numpy_size(aa)
    _even_size(n)
    var n_pair = n // 2
    var out = np.empty(2 * n_pair, dtype=np.float64)
    var pa = ptr_f64(aa)
    var po = ptr_f64(out)
    for k in range(n_pair):
        po[k] = pa[2 * k]
        po[n_pair + k] = pa[2 * k + 1]
    return out.reshape(2, n_pair)
