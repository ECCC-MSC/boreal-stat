"""Spectral wind transforms (legacy ``cwinds`` / ``QDAWG2``, ``gwtqd`` / ``GWAQD``)."""
from std.math import sqrt
from std.collections import List
from std.memory import Pointer
from std.python import Python, PythonObject
from cmcstat_kernel_parts.core import ensure_float64_contig, ptr_f64, numpy_size
from cmcstat_kernel_parts.alp import (
    dimgt2_triangular,
    alp_nalp0,
    alpini2,
    alpcal2,
    alpdy3,
    pack_p_kind0,
)
from cmcstat_kernel_parts.gaussg import gaussg16, trigl2_global
from cmcstat_kernel_parts.sfft import sfft_complex


def _triangular_la(lr: Int, lm: Int) raises -> Int:
    if lr < 1 or lm < 1 or lr < lm:
        raise Error("winds: need lr >= lm >= 1")
    return lm * lr - lm * (lm - 1) // 2


def _fill_epsi_law(lr: Int, lm: Int, lsr2: List[Int], mut epsi: List[Float64]) raises:
    """``EPSCAL`` into LAW-length EPSI (``LSR(2,*)`` indexing, 1-based → 0-based)."""
    var law = _triangular_la(lr + 1, lm)
    epsi.clear()
    for _ in range(law):
        epsi.append(0.0)
    var m = 1
    while m <= lm:
        var ms = m - 1
        var kl = lsr2[m]
        var kr = lsr2[m + 1] - 1
        var k1 = kl
        if m == 1:
            k1 = 2
        var k = k1
        while k <= kr:
            var ns = ms + (k - kl)
            var fnum = Float64(ns * ns - ms * ms)
            var fden = Float64(4 * ns * ns - 1)
            epsi[k - 1] = sqrt(fnum / fden)
            k += 1
        m += 1
    epsi[0] = 0.0


def qdawg2(
    lr: Int,
    lm: Int,
    lsr1: List[Int],
    lsr2: List[Int],
    epsi: List[Float64],
    q: Pointer[mut=True, Float64, MutUntrackedOrigin],
    d: Pointer[mut=True, Float64, MutUntrackedOrigin],
    mut u: List[Float64],
    mut v: List[Float64],
) raises:
    """Q,D (LA) → model U,V (LAW); legacy ``QDAWG2``."""
    var la = lsr1[lm + 1] - 1
    var law = lsr2[lm + 1] - 1
    u.clear()
    v.clear()
    for _ in range(2 * law):
        u.append(0.0)
        v.append(0.0)

    var m = 1
    while m <= lm:
        var ms = m - 1
        var fms = Float64(ms)
        var kl = lsr1[m]
        var kr = lsr1[m + 1] - 2
        if kr >= kl:
            var jl = lsr2[m]
            var fns = 0.0
            var iuv = jl
            var k = kl
            while k <= kr:
                var ns = ms + (k - kl)
                if ns != 0:
                    fns = Float64(ns)
                    var con = fms / (fns * (fns + 1.0))
                    iuv = jl + (k - kl)
                    var eps = epsi[iuv - 1] / fns
                    var epsr = epsi[iuv] / (fns + 1.0)
                    # Complex indices K, K-1, K+1 → packed 2*(k-1)
                    var k0 = 2 * (k - 1)
                    var km = 2 * (k - 2)
                    var kp = 2 * k
                    var iu = 2 * (iuv - 1)
                    # U = -EPS*Q(K-1) + EPSR*Q(K+1) - i*D(K)*CON
                    # -i*(dr+i di) = di - i dr
                    var ure = -eps * q[km] + epsr * q[kp] + con * d[k0 + 1]
                    var uim = -eps * q[km + 1] + epsr * q[kp + 1] - con * d[k0]
                    u[iu] = ure
                    u[iu + 1] = uim
                    # V = EPS*D(K-1) - EPSR*D(K+1) - i*Q(K)*CON
                    var vre = eps * d[km] - epsr * d[kp] + con * q[k0 + 1]
                    var vim = eps * d[km + 1] - epsr * d[kp + 1] - con * q[k0]
                    v[iu] = vre
                    v[iu + 1] = vim
                k += 1
            # Last two coefficients in each row of U,V
            fns = fns + 1.0
            var con2 = fms / (fns * (fns + 1.0))
            iuv = iuv + 1
            var iu1 = 2 * (iuv - 1)
            var kr0 = 2 * (kr - 1)
            var kr1 = 2 * kr
            u[iu1] = -(epsi[iuv - 1] / fns) * q[kr0] + con2 * d[kr1 + 1]
            u[iu1 + 1] = -(epsi[iuv - 1] / fns) * q[kr0 + 1] - con2 * d[kr1]
            v[iu1] = (epsi[iuv - 1] / fns) * d[kr0] + con2 * q[kr1 + 1]
            v[iu1 + 1] = (epsi[iuv - 1] / fns) * d[kr0 + 1] - con2 * q[kr1]

            iuv = iuv + 1
            fns = fns + 1.0
            var iu2 = 2 * (iuv - 1)
            u[iu2] = -(epsi[iuv - 1] / fns) * q[kr1]
            u[iu2 + 1] = -(epsi[iuv - 1] / fns) * q[kr1 + 1]
            v[iu2] = (epsi[iuv - 1] / fns) * d[kr1]
            v[iu2 + 1] = (epsi[iuv - 1] / fns) * d[kr1 + 1]
        else:
            # Triangular last row: one Q,D coeff
            var iuv = lsr2[lm]
            var k = lsr1[lm]
            var fns = Float64(lm - 1)
            var con = fms / (fns * (fns + 1.0))
            var iu0 = 2 * (iuv - 1)
            var k0 = 2 * (k - 1)
            u[iu0] = con * d[k0 + 1]
            u[iu0 + 1] = -con * d[k0]
            v[iu0] = con * q[k0 + 1]
            v[iu0 + 1] = -con * q[k0]
            iuv = iuv + 1
            fns = fns + 1.0
            var iu1 = 2 * (iuv - 1)
            u[iu1] = -(epsi[iuv - 1] / fns) * q[k0]
            u[iu1 + 1] = -(epsi[iuv - 1] / fns) * q[k0 + 1]
            v[iu1] = (epsi[iuv - 1] / fns) * d[k0]
            v[iu1 + 1] = (epsi[iuv - 1] / fns) * d[k0 + 1]
        m += 1

    # Mean U,V from Q(2), D(2) and EPSI(2)
    u[0] = q[2] * epsi[1]
    u[1] = q[3] * epsi[1]
    v[0] = -d[2] * epsi[1]
    v[1] = -d[3] * epsi[1]


def spectral_winds_from_qd(
    q_obj: PythonObject,
    d_obj: PythonObject,
    lr_obj: PythonObject,
    lm_obj: PythonObject,
) raises -> PythonObject:
    """Packed Q,D (2*LA) → packed U,V each (2*LAW); returns ``(u, v)``."""
    var np = Python.import_module("numpy")
    var lr = Int(py=lr_obj)
    var lm = Int(py=lm_obj)
    var qq = ensure_float64_contig(q_obj)
    var dd = ensure_float64_contig(d_obj)
    var la = _triangular_la(lr, lm)
    if numpy_size(qq) != 2 * la or numpy_size(dd) != 2 * la:
        raise Error("winds_from_qd: packed size != 2*LA")
    var lsr1 = List[Int]()
    var lsr2 = List[Int]()
    _ = dimgt2_triangular(lr, lm, lsr1, lsr2)
    var epsi = List[Float64]()
    _fill_epsi_law(lr, lm, lsr2, epsi)
    var u = List[Float64]()
    var v = List[Float64]()
    qdawg2(lr, lm, lsr1, lsr2, epsi, ptr_f64(qq), ptr_f64(dd), u, v)
    var law = la + lm
    var uo = np.empty(2 * law, dtype=np.float64)
    var vo = np.empty(2 * law, dtype=np.float64)
    var pu = ptr_f64(uo)
    var pv = ptr_f64(vo)
    var i = 0
    while i < 2 * law:
        pu[i] = u[i]
        pv[i] = v[i]
        i += 1
    var pack = Python.evaluate("lambda u, v: (u, v)")
    return pack(uo, vo)


def _build_p_dp_wossl(
    nlat: Int,
    lr: Int,
    lm: Int,
    lsr1: List[Int],
    lsr2: List[Int],
    mut p: List[Float64],
    mut dp: List[Float64],
    mut wossl: List[Float64],
) raises:
    """Gauss + Belousov P/DP tables + ``WOSSL = w/cos²φ`` for ``GWAQD``."""
    if nlat % 2 != 0:
        raise Error("qd_from_winds: nlat must be even")
    var ilath = nlat // 2
    var f = List[Float64]()
    var wt = List[Float64]()
    gaussg16(ilath, f, wt)
    trigl2_global(ilath, f, wt)
    wossl.clear()
    var i = 0
    while i < nlat:
        var s2 = f[i] * f[i]
        var c2 = 1.0 - s2
        if c2 < 1.0e-30:
            raise Error("qd_from_winds: cos²φ too small")
        wossl.append(wt[i] / c2)
        i += 1

    var ac = List[Float64]()
    var ad = List[Float64]()
    var ae = List[Float64]()
    var epsi = List[Float64]()
    var alp = List[Float64]()
    var dalp = List[Float64]()
    alpini2(lm, lsr2, ac, ad, ae, epsi)
    var nalp0 = alp_nalp0(lsr2)
    for _ in range(nalp0 * lm):
        alp.append(0.0)

    var la = lsr1[lm + 1] - 1
    p.clear()
    dp.clear()
    for _ in range(la * ilath):
        p.append(0.0)
        dp.append(0.0)

    var lat = 0
    while lat < ilath:
        alpcal2(lm, lsr2, f[lat], ac, ad, ae, epsi, alp)
        var t = 0
        while t < nalp0 * lm:
            if alp[t] < 1.0e-300 and alp[t] > -1.0e-300:
                alp[t] = 0.0
            t += 1
        alpdy3(lm, lsr2, epsi, alp, dalp)
        t = 0
        while t < nalp0 * lm:
            if dalp[t] < 1.0e-300 and dalp[t] > -1.0e-300:
                dalp[t] = 0.0
            t += 1
        var col_p = List[Float64]()
        var col_d = List[Float64]()
        pack_p_kind0(lm, lsr1, lsr2, alp, col_p)
        pack_p_kind0(lm, lsr1, lsr2, dalp, col_d)
        var n = 0
        while n < la:
            p[lat * la + n] = col_p[n]
            dp[lat * la + n] = col_d[n]
            n += 1
        lat += 1


def gwaqd_kind0(
    ilg: Int,
    nlat: Int,
    lm: Int,
    lsr1: List[Int],
    uu: Pointer[mut=True, Float64, MutUntrackedOrigin],
    vv: Pointer[mut=True, Float64, MutUntrackedOrigin],
    p: List[Float64],
    dp: List[Float64],
    wossl: List[Float64],
    mut q: List[Float64],
    mut d: List[Float64],
) raises:
    """Analysis ``GWAQD`` KIND=0: model winds → vorticity Q and divergence D."""
    var la = lsr1[lm + 1] - 1
    var ilath = nlat // 2
    q.clear()
    d.clear()
    for _ in range(2 * la):
        q.append(0.0)
        d.append(0.0)

    var uf_re = List[Float64]()
    var uf_im = List[Float64]()
    var vf_re = List[Float64]()
    var vf_im = List[Float64]()
    for _ in range(lm * nlat):
        uf_re.append(0.0)
        uf_im.append(0.0)
        vf_re.append(0.0)
        vf_im.append(0.0)

    var ovim = 1.0 / Float64(2 * ilg)
    var ccr = List[Float64]()
    var cci = List[Float64]()
    var chr = List[Float64]()
    var chi = List[Float64]()
    for _ in range(ilg):
        ccr.append(0.0)
        cci.append(0.0)

    # Per-latitude: complex FFT of (U, V) as (Re, Im)
    var j = 0
    while j < nlat:
        var i = 0
        while i < ilg:
            ccr[i] = uu[j * ilg + i] * ovim
            cci[i] = vv[j * ilg + i] * ovim
            i += 1
        sfft_complex(-1, ccr, cci, chr, chi)
        uf_re[0 * nlat + j] = 2.0 * chr[0]
        vf_re[0 * nlat + j] = 2.0 * chi[0]
        uf_im[0 * nlat + j] = 0.0
        vf_im[0 * nlat + j] = 0.0
        var m = 2
        while m <= lm:
            var idx = m - 1
            var cidx = ilg + 1 - m
            uf_re[idx * nlat + j] = chr[idx] + chr[cidx]
            uf_im[idx * nlat + j] = chi[idx] - chi[cidx]
            vf_re[idx * nlat + j] = chi[idx] + chi[cidx]
            vf_im[idx * nlat + j] = -chr[idx] + chr[cidx]
            m += 1
        j += 1

    var m = 1
    while m <= lm:
        var am = Float64(m - 1)
        var nli = lsr1[m]
        var nlf = lsr1[m + 1] - 1
        var nld = nlf - nli + 1
        var d_re = List[Float64]()
        var d_im = List[Float64]()
        var q_re = List[Float64]()
        var q_im = List[Float64]()
        var n = 0
        while n < nld:
            d_re.append(0.0)
            d_im.append(0.0)
            q_re.append(0.0)
            q_im.append(0.0)
            n += 1
        var j1 = 0
        while j1 < ilath:
            var j2 = nlat - 1 - j1
            var sv = -1.0
            var sd = -1.0
            n = 0
            while n < nld:
                sv = -sv
                var pn = p[j1 * la + (nli - 1 + n)]
                var dpn = dp[j1 * la + (nli - 1 + n)]
                var w1 = wossl[j1]
                var w2 = wossl[j2]
                # Vorticity → Q
                q_re[n] = q_re[n] + w1 * (
                    uf_re[(m - 1) * nlat + j1] * dpn
                    - am * vf_im[(m - 1) * nlat + j1] * pn
                ) - sv * w2 * (
                    uf_re[(m - 1) * nlat + j2] * dpn
                    + am * vf_im[(m - 1) * nlat + j2] * pn
                )
                q_im[n] = q_im[n] + w1 * (
                    uf_im[(m - 1) * nlat + j1] * dpn
                    + am * vf_re[(m - 1) * nlat + j1] * pn
                ) - sv * w2 * (
                    uf_im[(m - 1) * nlat + j2] * dpn
                    - am * vf_re[(m - 1) * nlat + j2] * pn
                )
                n += 1
            n = 0
            while n < nld:
                sd = -sd
                var pn = p[j1 * la + (nli - 1 + n)]
                var dpn = dp[j1 * la + (nli - 1 + n)]
                var w1 = wossl[j1]
                var w2 = wossl[j2]
                d_re[n] = d_re[n] - w1 * (
                    vf_re[(m - 1) * nlat + j1] * dpn
                    + am * uf_im[(m - 1) * nlat + j1] * pn
                ) + sd * w2 * (
                    vf_re[(m - 1) * nlat + j2] * dpn
                    - am * uf_im[(m - 1) * nlat + j2] * pn
                )
                d_im[n] = d_im[n] - w1 * (
                    vf_im[(m - 1) * nlat + j1] * dpn
                    - am * uf_re[(m - 1) * nlat + j1] * pn
                ) + sd * w2 * (
                    vf_im[(m - 1) * nlat + j2] * dpn
                    + am * uf_re[(m - 1) * nlat + j2] * pn
                )
                n += 1
            j1 += 1
        n = 0
        while n < nld:
            var ix = 2 * (nli - 1 + n)
            d[ix] = d_re[n]
            d[ix + 1] = d_im[n]
            q[ix] = q_re[n]
            q[ix + 1] = q_im[n]
            n += 1
        m += 1


def spectral_qd_from_winds(
    u_obj: PythonObject,
    v_obj: PythonObject,
    nmax_obj: PythonObject,
) raises -> PythonObject:
    """Gaussian model U,V ``(nlat,nlon)`` → packed Q,D; returns ``(q, d, lr, lm)``."""
    var np = Python.import_module("numpy")
    var uu = ensure_float64_contig(u_obj)
    var vv = ensure_float64_contig(v_obj)
    var shape = uu.shape
    var nlat = Int(py=shape[0])
    var nlon = Int(py=shape[1])
    if Int(py=vv.shape[0]) != nlat or Int(py=vv.shape[1]) != nlon:
        raise Error("qd_from_winds: U/V shape mismatch")
    if nlon % 2 != 0:
        raise Error("qd_from_winds: nlon must be even")
    var nmax = Int(py=nmax_obj)
    if nmax < 0:
        nmax = min(nlat - 1, nlon // 2 - 1)
    nmax = min(nmax, min(nlat - 1, nlon // 2 - 1))
    if nmax < 1:
        raise Error("qd_from_winds: nmax too small")
    var lr = nmax + 1
    var lm = lr
    var lsr1 = List[Int]()
    var lsr2 = List[Int]()
    var la = dimgt2_triangular(lr, lm, lsr1, lsr2)
    var p = List[Float64]()
    var dp = List[Float64]()
    var wossl = List[Float64]()
    _build_p_dp_wossl(nlat, lr, lm, lsr1, lsr2, p, dp, wossl)

    var uflat = np.ascontiguousarray(uu.reshape(nlat, nlon), dtype=np.float64)
    var vflat = np.ascontiguousarray(vv.reshape(nlat, nlon), dtype=np.float64)
    # Pack U|V for single-base optional later; use two ptrs for now (elementwise FFT ok)
    var q = List[Float64]()
    var d = List[Float64]()
    gwaqd_kind0(
        nlon, nlat, lm, lsr1, ptr_f64(uflat), ptr_f64(vflat), p, dp, wossl, q, d
    )
    var qo = np.empty(2 * la, dtype=np.float64)
    var do_ = np.empty(2 * la, dtype=np.float64)
    var pq = ptr_f64(qo)
    var pd = ptr_f64(do_)
    var i = 0
    while i < 2 * la:
        pq[i] = q[i]
        pd[i] = d[i]
        i += 1
    var pack = Python.evaluate("lambda q, d, lr, lm: (q, d, int(lr), int(lm))")
    return pack(qo, do_, lr, lm)


def _alp_flat_law(
    lm: Int,
    lsr2: List[Int],
    alp: List[Float64],
    mut flat: List[Float64],
) raises:
    """Pack Belousov column into LAW-length vector (``EPSCAL`` / ``ALPALL`` layout)."""
    var nalp0 = alp_nalp0(lsr2)
    var law = lsr2[lm + 1] - 1
    flat.clear()
    for _ in range(law + 1):
        flat.append(0.0)
    var m = 1
    while m <= lm:
        var lr_row = lsr2[m + 1] - lsr2[m]
        var base = lsr2[m] - 1
        var n = 0
        while n < lr_row:
            flat[base + n] = alp[(m - 1) * nalp0 + n]
            n += 1
        m += 1


def _ifft_fourier_pair(
    nlon: Int,
    lm: Int,
    re_a: List[Float64],
    im_a: List[Float64],
    re_b: List[Float64],
    im_b: List[Float64],
    mut ccr: List[Float64],
    mut cci: List[Float64],
    mut chr: List[Float64],
    mut chi: List[Float64],
    mut ga: List[Float64],
    mut gb: List[Float64],
) raises:
    """COFG-style inverse: Fourier pair (a,b) → two real longitude grids."""
    var i = 0
    while i < nlon:
        ccr[i] = 0.0
        cci[i] = 0.0
        i += 1
    ccr[0] = re_a[0]
    cci[0] = re_b[0]
    var m = 2
    while m <= lm:
        var idx = m - 1
        var cidx = nlon + 1 - m
        ccr[idx] = re_a[idx] - im_b[idx]
        cci[idx] = im_a[idx] + re_b[idx]
        ccr[cidx] = re_a[idx] + im_b[idx]
        cci[cidx] = -im_a[idx] + re_b[idx]
        m += 1
    sfft_complex(+1, ccr, cci, chr, chi)
    ga.clear()
    gb.clear()
    i = 0
    while i < nlon:
        ga.append(chr[i])
        gb.append(chi[i])
        i += 1


def spectral_v_dot_grad_x(
    u_obj: PythonObject,
    v_obj: PythonObject,
    x_obj: PythonObject,
    nlat_obj: PythonObject,
    nlon_obj: PythonObject,
    lr_obj: PythonObject,
    lm_obj: PythonObject,
) raises -> PythonObject:
    """Packed U,V (LAW) + X (LA) → packed V·∇X (LA); legacy ``spvdgx`` / ``SPVD``."""
    var np = Python.import_module("numpy")
    var nlat = Int(py=nlat_obj)
    var nlon = Int(py=nlon_obj)
    var lr = Int(py=lr_obj)
    var lm = Int(py=lm_obj)
    if nlat % 2 != 0 or nlon % 2 != 0:
        raise Error("v_dot_grad_x: nlat/nlon must be even")
    var uu = ensure_float64_contig(u_obj)
    var vv = ensure_float64_contig(v_obj)
    var xx = ensure_float64_contig(x_obj)
    var la = _triangular_la(lr, lm)
    var law = la + lm
    if numpy_size(uu) != 2 * law or numpy_size(vv) != 2 * law:
        raise Error("v_dot_grad_x: U/V size != 2*LAW")
    if numpy_size(xx) != 2 * la:
        raise Error("v_dot_grad_x: X size != 2*LA")

    var lsr1 = List[Int]()
    var lsr2 = List[Int]()
    _ = dimgt2_triangular(lr, lm, lsr1, lsr2)

    var f = List[Float64]()
    var wt = List[Float64]()
    gaussg16(nlat // 2, f, wt)
    trigl2_global(nlat // 2, f, wt)

    var ac = List[Float64]()
    var ad = List[Float64]()
    var ae = List[Float64]()
    var epsi = List[Float64]()
    alpini2(lm, lsr2, ac, ad, ae, epsi)
    var nalp0 = alp_nalp0(lsr2)
    var alp = List[Float64]()
    var dalp = List[Float64]()
    for _ in range(nalp0 * lm):
        alp.append(0.0)

    var pu = ptr_f64(uu)
    var pv = ptr_f64(vv)
    var px = ptr_f64(xx)
    var out = List[Float64]()
    for _ in range(2 * la):
        out.append(0.0)

    var ccr = List[Float64]()
    var cci = List[Float64]()
    var chr = List[Float64]()
    var chi = List[Float64]()
    for _ in range(nlon):
        ccr.append(0.0)
        cci.append(0.0)

    var ih = 0
    while ih < nlat:
        alpcal2(lm, lsr2, f[ih], ac, ad, ae, epsi, alp)
        alpdy3(lm, lsr2, epsi, alp, dalp)
        var alp_f = List[Float64]()
        var dalp_f = List[Float64]()
        _alp_flat_law(lm, lsr2, alp, alp_f)
        _alp_flat_law(lm, lsr2, dalp, dalp_f)

        var fu_re = List[Float64]()
        var fu_im = List[Float64]()
        var fv_re = List[Float64]()
        var fv_im = List[Float64]()
        var fx_re = List[Float64]()
        var fx_im = List[Float64]()
        var fdx_re = List[Float64]()
        var fdx_im = List[Float64]()
        for _ in range(lm):
            fu_re.append(0.0)
            fu_im.append(0.0)
            fv_re.append(0.0)
            fv_im.append(0.0)
            fx_re.append(0.0)
            fx_im.append(0.0)
            fdx_re.append(0.0)
            fdx_im.append(0.0)

        var m = 1
        while m <= lm:
            var na = lsr2[m]
            var nl = lsr2[m]
            var nr = lsr2[m + 1] - 1
            var ac1 = 0.0
            var ac2 = 0.0
            var bc1 = 0.0
            var bc2 = 0.0
            var nb = na
            var n = nl
            while n <= nr:
                var ix = 2 * (n - 1)
                var ap = alp_f[nb - 1]
                ac1 = ac1 + ap * pu[ix]
                ac2 = ac2 + ap * pu[ix + 1]
                bc1 = bc1 + ap * pv[ix]
                bc2 = bc2 + ap * pv[ix + 1]
                nb += 1
                n += 1
            fu_re[m - 1] = ac1
            fu_im[m - 1] = ac2
            fv_re[m - 1] = bc1
            fv_im[m - 1] = bc2

            na = lsr2[m]
            nl = lsr1[m]
            nr = lsr1[m + 1] - 1
            ac1 = 0.0
            ac2 = 0.0
            var dc1 = 0.0
            var dc2 = 0.0
            nb = na
            n = nl
            while n <= nr:
                var ix = 2 * (n - 1)
                var ap = alp_f[nb - 1]
                var dpv = dalp_f[nb - 1]
                ac1 = ac1 + ap * px[ix]
                ac2 = ac2 + ap * px[ix + 1]
                dc1 = dc1 + dpv * px[ix]
                dc2 = dc2 + dpv * px[ix + 1]
                nb += 1
                n += 1
            fx_re[m - 1] = ac1
            fx_im[m - 1] = ac2
            fdx_re[m - 1] = dc1
            fdx_im[m - 1] = dc2
            m += 1

        var flx_re = List[Float64]()
        var flx_im = List[Float64]()
        m = 0
        while m < lm:
            var am = Float64(m)
            flx_re.append(-am * fx_im[m])
            flx_im.append(am * fx_re[m])
            m += 1

        var gu = List[Float64]()
        var gv = List[Float64]()
        var glx = List[Float64]()
        var gdx = List[Float64]()
        _ifft_fourier_pair(
            nlon, lm, fu_re, fu_im, fv_re, fv_im, ccr, cci, chr, chi, gu, gv
        )
        _ifft_fourier_pair(
            nlon, lm, flx_re, flx_im, fdx_re, fdx_im, ccr, cci, chr, chi, glx, gdx
        )

        var cossq = 1.0 - f[ih] * f[ih]
        var prod = List[Float64]()
        var i = 0
        while i < nlon:
            prod.append((gu[i] * glx[i] + gv[i] * gdx[i]) / cossq)
            i += 1

        i = 0
        while i < nlon:
            ccr[i] = prod[i] / Float64(2 * nlon)
            cci[i] = 0.0
            i += 1
        sfft_complex(-1, ccr, cci, chr, chi)
        var ap_re = List[Float64]()
        var ap_im = List[Float64]()
        ap_re.append(2.0 * chr[0])
        ap_im.append(0.0)
        m = 2
        while m <= lm:
            var idx = m - 1
            var cidx = nlon + 1 - m
            ap_re.append(chr[idx] + chr[cidx])
            ap_im.append(chi[idx] - chi[cidx])
            m += 1

        var wlj = wt[ih]
        m = 1
        while m <= lm:
            var na = lsr2[m]
            var nl = lsr1[m]
            var nr = lsr1[m + 1] - 1
            var f1 = ap_re[m - 1]
            var f2 = ap_im[m - 1]
            var nb = na
            var n = nl
            while n <= nr:
                var wp = alp_f[nb - 1] * wlj
                var ix = 2 * (n - 1)
                out[ix] = out[ix] + wp * f1
                out[ix + 1] = out[ix + 1] + wp * f2
                nb += 1
                n += 1
            m += 1
        ih += 1

    var o = np.empty(2 * la, dtype=np.float64)
    var po = ptr_f64(o)
    var i = 0
    while i < 2 * la:
        po[i] = out[i]
        i += 1
    return o
