"""Belousov associated Legendre (legacy ``ALPINI2`` / ``ALPCAL2`` from ``alp.f``)."""
from std.math import sqrt
from std.collections import List


def dimgt2_triangular(lr: Int, lm: Int, mut lsr1: List[Int], mut lsr2: List[Int]) raises -> Int:
    """Fill 1-based ``LSR(1,*)`` / ``LSR(2,*)`` for triangular KIND=0; return ``LA``."""
    if lr < 1 or lm < 1 or lr < lm:
        raise Error("dimgt2: need lr >= lm >= 1")
    lsr1.clear()
    lsr2.clear()
    # Index 0 unused (Fortran 1-based); size lm+2 so lsr[lm+1] is valid.
    for _ in range(lm + 2):
        lsr1.append(0)
        lsr2.append(0)
    lsr1[1] = 1
    lsr2[1] = 1
    var m = 2
    while m <= lm + 1:
        lsr1[m] = lsr1[m - 1] + lr - (m - 2)
        lsr2[m] = lsr2[m - 1] + lr - (m - 3)
        m += 1
    return lsr1[lm + 1] - 1


def alp_nalp0(lsr2: List[Int]) -> Int:
    """``NALP0 = LSR(2,2) - 1`` (ALP column height for m=0)."""
    return lsr2[2] - 1


def _c_bel(m: Int, n: Int) -> Float64:
    var mf = Float64(m)
    var nf = Float64(n)
    var num = (2.0 * nf + 1.0) * (nf + mf - 1.0) * (nf + mf - 3.0)
    var den = (2.0 * nf - 3.0) * (nf + mf) * (nf + mf - 2.0)
    return sqrt(num / den)


def _d_bel(m: Int, n: Int) -> Float64:
    var mf = Float64(m)
    var nf = Float64(n)
    var num = (2.0 * nf + 1.0) * (nf + mf - 1.0) * (nf - mf + 1.0)
    var den = (2.0 * nf - 1.0) * (nf + mf) * (nf + mf - 2.0)
    return sqrt(num / den)


def _e_bel(m: Int, n: Int) -> Float64:
    var mf = Float64(m)
    var nf = Float64(n)
    var num = (2.0 * nf + 1.0) * (nf - mf)
    var den = (2.0 * nf - 1.0) * (nf + mf)
    return sqrt(num / den)


def alpini2(
    lm: Int,
    lsr2: List[Int],
    mut ac: List[Float64],
    mut ad: List[Float64],
    mut ae: List[Float64],
    mut epsi: List[Float64],
) raises:
    """Precompute Belousov ``AC,AD,AE`` and ``EPSI`` (``ALPINI2``).

    Column-major layout ``(nalp0, lm)`` flattened as ``idx = (m)*nalp0 + (n)``
    with 0-based ``m`` in ``0..lm-1`` and ``n`` in ``0..nalp0-1``.
    """
    var nalp0 = alp_nalp0(lsr2)
    var ntot = nalp0 * lm
    ac.clear()
    ad.clear()
    ae.clear()
    epsi.clear()
    for _ in range(ntot):
        ac.append(0.0)
        ad.append(0.0)
        ae.append(0.0)
        epsi.append(0.0)

    var m = 1
    while m <= lm:
        var ms = m - 1
        var n1 = 1
        if ms == 0:
            n1 = 2
        var lr_row = lsr2[m + 1] - lsr2[m]
        var n = n1
        while n <= lr_row:
            var ns = ms + n - 1
            var fnum = Float64(ns * ns - ms * ms)
            var fden = Float64(4 * ns * ns - 1)
            epsi[(m - 1) * nalp0 + (n - 1)] = sqrt(fnum / fden)
            n += 1
        m += 1
    epsi[0] = 0.0

    m = 3
    while m <= lm:
        var n = 1
        while n <= nalp0:
            var mz = m - 1
            var nz = mz + n - 1
            var ix = (m - 1) * nalp0 + (n - 1)
            ac[ix] = _c_bel(mz, nz)
            ad[ix] = _d_bel(mz, nz)
            ae[ix] = _e_bel(mz, nz)
            n += 1
        m += 1


def alpcal2(
    lm: Int,
    lsr2: List[Int],
    sinlat: Float64,
    ac: List[Float64],
    ad: List[Float64],
    ae: List[Float64],
    epsi: List[Float64],
    mut alp: List[Float64],
) raises:
    """Evaluate orthonormal Belousov ALP at ``sinlat`` (``ALPCAL2``)."""
    var nalp0 = alp_nalp0(lsr2)
    var ntot = nalp0 * lm
    if len(alp) != ntot:
        alp.clear()
        for _ in range(ntot):
            alp.append(0.0)

    var m = 1
    while m <= lm:
        var lr_row = lsr2[m + 1] - lsr2[m]
        var col = m - 1
        if m == 1 or m == 2:
            if m == 1:
                alp[col * nalp0 + 0] = sqrt(0.5)
            else:
                alp[col * nalp0 + 0] = sqrt(0.75 * (1.0 - sinlat * sinlat))
            alp[col * nalp0 + 1] = (
                sinlat * alp[col * nalp0 + 0] / epsi[col * nalp0 + 1]
            )
            var n = 3
            while n <= lr_row:
                var nm1 = col * nalp0 + (n - 2)
                var nm2 = col * nalp0 + (n - 3)
                var nn = col * nalp0 + (n - 1)
                alp[nn] = (
                    sinlat * alp[nm1] - epsi[nm1] * alp[nm2]
                ) / epsi[nn]
                n += 1
        else:
            var ix0 = col * nalp0
            var ixm2 = (col - 2) * nalp0
            alp[ix0] = ac[ix0] * alp[ixm2] - ad[ix0] * alp[ixm2 + 1] * sinlat
            var n = 2
            while n <= lr_row - 1:
                var ix = col * nalp0 + (n - 1)
                alp[ix] = (
                    ac[ix] * alp[ixm2 + (n - 1)]
                    - ad[ix] * alp[ixm2 + n] * sinlat
                    + ae[ix] * alp[col * nalp0 + (n - 2)] * sinlat
                )
                n += 1
            var lr0 = col * nalp0 + (lr_row - 1)
            var lrm1 = col * nalp0 + (lr_row - 2)
            var lrm2 = col * nalp0 + (lr_row - 3)
            alp[lr0] = (
                sinlat * alp[lrm1] - epsi[lrm1] * alp[lrm2]
            ) / epsi[lr0]
        m += 1


def pack_p_kind0(
    lm: Int,
    lsr1: List[Int],
    lsr2: List[Int],
    alp: List[Float64],
    mut p_col: List[Float64],
) raises:
    """Pack ALP → SPEC-shaped column ``P(:,lat)`` (``LGTST`` KIND=0, PAS=1)."""
    var nalp0 = alp_nalp0(lsr2)
    var la = lsr1[lm + 1] - 1
    p_col.clear()
    for _ in range(la):
        p_col.append(0.0)
    var l = 0
    # m = 0: K = 1 .. LSR(2,2)-2
    var kr = lsr2[2] - 2
    var k = 1
    while k <= kr:
        p_col[l] = alp[0 * nalp0 + (k - 1)]
        l += 1
        k += 1
    var m = 2
    while m <= lm:
        kr = lsr2[m + 1] - lsr2[m] - 1
        k = 1
        while k <= kr:
            p_col[l] = alp[(m - 1) * nalp0 + (k - 1)]
            l += 1
            k += 1
        m += 1
    if l != la:
        raise Error("pack_p_kind0: length mismatch")


def alpdy3(
    lm: Int,
    lsr2: List[Int],
    epsi: List[Float64],
    alp: List[Float64],
    mut dalp: List[Float64],
) raises:
    """``DALP`` from Belousov ALP (legacy ``ALPDY3``)."""
    var nalp0 = alp_nalp0(lsr2)
    var ntot = nalp0 * lm
    dalp.clear()
    for _ in range(ntot):
        dalp.append(0.0)
    var m = 1
    while m <= lm:
        var lr_row = lsr2[m + 1] - lsr2[m]
        var col = m - 1
        var n = 1
        while n <= lr_row - 1:
            var fns = Float64(m + n - 2)
            var alpilm = 0.0
            if n > 1:
                alpilm = alp[col * nalp0 + (n - 2)]
            dalp[col * nalp0 + (n - 1)] = (
                (fns + 1.0) * epsi[col * nalp0 + (n - 1)] * alpilm
                - fns * epsi[col * nalp0 + n] * alp[col * nalp0 + n]
            )
            n += 1
        dalp[col * nalp0 + (lr_row - 1)] = 0.0
        m += 1
