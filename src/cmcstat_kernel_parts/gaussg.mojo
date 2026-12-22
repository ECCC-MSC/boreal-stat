"""Gaussian latitudes / weights (legacy ``GAUSSG16`` + ``TRIGL2``, Float64)."""
from std.math import sqrt, sin, cos, acos, atan, abs
from std.collections import List

comptime PI = 3.14159265358979323846264338327950288


def ordleg64(coa: Float64, ir: Int) raises -> Float64:
    """Ordinary Legendre polynomial of order ``ir`` at ``coa`` (``ordleg16``)."""
    var zero = 0.0
    var un = 1.0
    var deux = 2.0
    var sqr2 = sqrt(deux)
    var irpp = ir + 1
    var irppm = irpp - 1
    # coa = cos(colatitude); delta = colatitude
    var delta = acos(coa)
    var theta = delta
    var c1 = sqr2
    var fn2_last = 0.0
    var n = 1
    while n <= irppm:
        var dn = Float64(n)
        var fn2 = deux * dn
        fn2_last = fn2
        var fn2sq = fn2 * fn2
        c1 = c1 * sqrt(un - un / fn2sq)
        n += 1
    n = irppm
    var fn_ord = Float64(n)
    var ang = fn_ord * theta
    var s1 = zero
    var c4 = un
    var a = -un
    var b = zero
    var n1 = n + 1
    var kk = 1
    while kk <= n1:
        var k = kk - 1
        if k == n:
            c4 = c4 / deux
        s1 = s1 + c4 * cos(ang)
        a = a + deux
        b = b + un
        var fk = Float64(k)
        ang = theta * (fn_ord - fk - deux)
        c4 = (a * (fn_ord - b + un) / (b * (fn2_last - a))) * c4
        kk += 2
    return s1 * c1


def gaussg16(nzero: Int, mut f: List[Float64], mut wt: List[Float64]) raises:
    """Northern-hemisphere Gauss roots ``F=cos(colat)`` and weights (``GAUSSG16``)."""
    if nzero < 1:
        raise Error("gaussg16: nzero < 1")
    f.clear()
    wt.clear()
    for _ in range(nzero):
        f.append(0.0)
        wt.append(0.0)

    var un = 1.0
    var deux = 2.0
    var quatre = 4.0
    var xlim = 1.0e-12
    var point5 = 0.5
    var pi = quatre * atan(un)
    var ir = 2 * nzero
    var fi0 = Float64(ir)
    var fi1 = fi0 + un
    var fn_half = Float64(nzero)
    var dn = fi0 / sqrt(quatre * fi0 * fi0 - un)
    var dn1 = fi1 / sqrt(quatre * fi1 * fi1 - un)
    var a = dn1 * fi0
    var b = dn * fi1
    var irp = ir + 1
    var irm = ir - 1

    var i = 1
    while i <= nzero:
        var di = Float64(i)
        var dot = di - un
        var fi = -pi * point5 * (dot + point5) / fn_half + pi * point5
        fi = sin(fi)
        while True:
            var g = ordleg64(fi, ir)
            var gm = ordleg64(fi, irm)
            var gp = ordleg64(fi, irp)
            var gt = (a * gp - b * gm) / (fi * fi - un)
            var ftemp = fi - g / gt
            var gtemp = fi - ftemp
            fi = ftemp
            if abs(gtemp) <= xlim:
                break
        var c = deux * (un - fi * fi)
        var d = ordleg64(fi, irm)
        d = d * d * fi0 * fi0
        c = c * (fi0 - point5) / d
        d = sqrt(un - fi * fi)
        f[i - 1] = fi
        wt[i - 1] = c
        i += 1


def trigl2_global(
    ilath: Int,
    mut sr: List[Float64],
    mut wr: List[Float64],
) raises:
    """Expand NH Gauss arrays to global S→N (``TRIGL2`` KIND=0).

    On entry ``sr``/``wr`` length ``ilath`` (NH, N→S). On exit length ``2*ilath``
    ordered south→north; ``sr`` is ``sin(lat)``.
    """
    var ilat = ilath * 2
    # GAUSSG stores F=cos(colat)=sin(lat) for NH. Mirror like TRIGL2.
    var sr_nh = List[Float64]()
    var wr_nh = List[Float64]()
    var j = 0
    while j < ilath:
        sr_nh.append(sr[j])
        wr_nh.append(wr[j])
        j += 1
    sr.clear()
    wr.clear()
    for _ in range(ilat):
        sr.append(0.0)
        wr.append(0.0)
    j = 1
    while j <= ilath:
        var k = ilat + 1 - j
        # Fortran 1-based J,K → 0-based j-1, k-1
        wr[k - 1] = wr_nh[j - 1]
        wr[j - 1] = wr_nh[j - 1]
        sr[k - 1] = sr_nh[j - 1]
        sr[j - 1] = -sr_nh[j - 1]
        j += 1
