"""Unnormalized complex DFT matching classic ``SFFT`` (IS=±1, no 1/N).

Bluestein chirp-z for arbitrary ``N`` (Temperton Stockham I/O compatible).
"""
from std.math import sin, cos
from std.collections import List

comptime PI = 3.14159265358979323846264338327950288
comptime TWO_PI = 2.0 * PI


def _next_pow2(n: Int) -> Int:
    var p = 1
    while p < n:
        p = p * 2
    return p


def _fft_radix2(mut re: List[Float64], mut im: List[Float64], isign: Int) raises:
    """In-place Cooley–Tukey radix-2; ``isign=-1`` forward, ``+1`` inverse."""
    var n = len(re)
    if n == 0 or (n & (n - 1)) != 0:
        raise Error("fft_radix2: length must be power of 2")
    var j = 0
    var i = 0
    while i < n:
        if i < j:
            var tr = re[i]
            var ti = im[i]
            re[i] = re[j]
            im[i] = im[j]
            re[j] = tr
            im[j] = ti
        var m = n >> 1
        while m >= 1 and j >= m:
            j = j - m
            m = m >> 1
        j = j + m
        i += 1
    var len_ = 2
    while len_ <= n:
        var half = len_ >> 1
        var ang = Float64(isign) * TWO_PI / Float64(len_)
        var wlen_r = cos(ang)
        var wlen_i = sin(ang)
        var i0 = 0
        while i0 < n:
            var wr = 1.0
            var wi = 0.0
            var k = 0
            while k < half:
                var i1 = i0 + k
                var i2 = i1 + half
                var tr = wr * re[i2] - wi * im[i2]
                var ti = wr * im[i2] + wi * re[i2]
                re[i2] = re[i1] - tr
                im[i2] = im[i1] - ti
                re[i1] = re[i1] + tr
                im[i1] = im[i1] + ti
                var nwr = wr * wlen_r - wi * wlen_i
                wi = wr * wlen_i + wi * wlen_r
                wr = nwr
                k += 1
            i0 += len_
        len_ = len_ << 1


def sfft_complex(
    isign: Int,
    mut ccr: List[Float64],
    mut cci: List[Float64],
    mut chr: List[Float64],
    mut chi: List[Float64],
) raises:
    """``SFFT``-compatible planar complex transform; result in ``chr/chi``."""
    var n = len(ccr)
    if len(cci) != n or n < 1:
        raise Error("sfft_complex: size mismatch")

    # Direct DFT for small N (exact match to SFFT definition).
    if n <= 64:
        chr.clear()
        chi.clear()
        var k = 0
        while k < n:
            var sr = 0.0
            var si = 0.0
            var j = 0
            while j < n:
                var ang = Float64(isign) * TWO_PI * Float64(j) * Float64(k) / Float64(n)
                var wr = cos(ang)
                var wi = sin(ang)
                sr = sr + ccr[j] * wr - cci[j] * wi
                si = si + ccr[j] * wi + cci[j] * wr
                j += 1
            chr.append(sr)
            chi.append(si)
            k += 1
        return

    # Bluestein for larger N
    var n2 = _next_pow2(2 * n - 1)
    var ar = List[Float64]()
    var ai = List[Float64]()
    var br = List[Float64]()
    var bi = List[Float64]()
    var t = 0
    while t < n2:
        ar.append(0.0)
        ai.append(0.0)
        br.append(0.0)
        bi.append(0.0)
        t += 1

    var j = 0
    while j < n:
        var ang = Float64(isign) * PI * Float64(j * j) / Float64(n)
        var cr = cos(ang)
        var ci = sin(ang)
        ar[j] = ccr[j] * cr - cci[j] * ci
        ai[j] = ccr[j] * ci + cci[j] * cr
        j += 1

    j = 0
    while j < n:
        var ang = -Float64(isign) * PI * Float64(j * j) / Float64(n)
        br[j] = cos(ang)
        bi[j] = sin(ang)
        if j > 0:
            br[n2 - j] = br[j]
            bi[n2 - j] = bi[j]
        j += 1

    _fft_radix2(ar, ai, -1)
    _fft_radix2(br, bi, -1)
    j = 0
    while j < n2:
        var tr = ar[j] * br[j] - ai[j] * bi[j]
        var ti = ar[j] * bi[j] + ai[j] * br[j]
        ar[j] = tr
        ai[j] = ti
        j += 1
    _fft_radix2(ar, ai, +1)
    var inv = 1.0 / Float64(n2)
    chr.clear()
    chi.clear()
    j = 0
    while j < n:
        var xr = ar[j] * inv
        var xi = ai[j] * inv
        var ang = Float64(isign) * PI * Float64(j * j) / Float64(n)
        var cr = cos(ang)
        var ci = sin(ang)
        chr.append(xr * cr - xi * ci)
        chi.append(xr * ci + xi * cr)
        j += 1
