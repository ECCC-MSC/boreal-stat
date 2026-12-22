"""Grid ↔ spectral transforms (legacy ``GCOF`` / ``COFG`` / ``ggacof`` / ``cofagg``)."""
from std.collections import List
from std.memory import Pointer
from std.python import Python, PythonObject
from cmcstat_kernel_parts.core import ensure_float64_contig, ptr_f64, numpy_size
from cmcstat_kernel_parts.alp import (
    dimgt2_triangular,
    alp_nalp0,
    alpini2,
    alpcal2,
    pack_p_kind0,
)
from cmcstat_kernel_parts.gaussg import gaussg16, trigl2_global
from cmcstat_kernel_parts.sfft import sfft_complex


def _triangular_la(lr: Int, lm: Int) -> Int:
    return lm * lr - lm * (lm - 1) // 2


def _build_p_table(
    nlat: Int,
    lr: Int,
    lm: Int,
    lsr1: List[Int],
    lsr2: List[Int],
    mut sinlat: List[Float64],
    mut weight: List[Float64],
    mut p: List[Float64],
) raises:
    """Gauss setup + ``P(LA, ILATH)`` for KIND=0."""
    if nlat % 2 != 0:
        raise Error("ggacof: nlat must be even")
    var ilath = nlat // 2
    var f = List[Float64]()
    var wt = List[Float64]()
    gaussg16(ilath, f, wt)
    trigl2_global(ilath, f, wt)
    sinlat.clear()
    weight.clear()
    var i = 0
    while i < nlat:
        sinlat.append(f[i])
        weight.append(wt[i])
        i += 1

    var ac = List[Float64]()
    var ad = List[Float64]()
    var ae = List[Float64]()
    var epsi = List[Float64]()
    var alp = List[Float64]()
    alpini2(lm, lsr2, ac, ad, ae, epsi)
    var nalp0 = alp_nalp0(lsr2)
    for _ in range(nalp0 * lm):
        alp.append(0.0)

    var la = lsr1[lm + 1] - 1
    p.clear()
    for _ in range(la * ilath):
        p.append(0.0)

    var lat = 0
    while lat < ilath:
        alpcal2(lm, lsr2, sinlat[lat], ac, ad, ae, epsi, alp)
        # underflow clamp
        var t = 0
        while t < nalp0 * lm:
            if alp[t] < 1.0e-300 and alp[t] > -1.0e-300:
                alp[t] = 0.0
            t += 1
        var col = List[Float64]()
        pack_p_kind0(lm, lsr1, lsr2, alp, col)
        # Fortran P(LA,ILATH) column-major → flat index lat*LA + n
        var n = 0
        while n < la:
            p[lat * la + n] = col[n]
            n += 1
        lat += 1


def gcof_kind0(
    ilg: Int,
    nlat: Int,
    lr: Int,
    lm: Int,
    lsr1: List[Int],
    grid: Pointer[mut=True, Float64, MutUntrackedOrigin],
    p: List[Float64],
    weight: List[Float64],
    mut spec: List[Float64],
) raises:
    """Analysis ``GCOF`` KIND=0: grid ``(ilg, nlat)`` column-major → packed SPEC."""
    var la = lsr1[lm + 1] - 1
    var ilath = nlat // 2
    spec.clear()
    for _ in range(2 * la):
        spec.append(0.0)

    # AP(2, ILH, ILAT) — ILH = ilg/2+1 but we only need LM modes
    var ap_re = List[Float64]()
    var ap_im = List[Float64]()
    for _ in range(lm * nlat):
        ap_re.append(0.0)
        ap_im.append(0.0)

    var ovim = 1.0 / Float64(2 * ilg)
    var ccr = List[Float64]()
    var cci = List[Float64]()
    var chr = List[Float64]()
    var chi = List[Float64]()
    for _ in range(ilg):
        ccr.append(0.0)
        cci.append(0.0)

    # FFT adjacent latitude pairs
    var j1 = 0
    while j1 < nlat:
        var j2 = j1 + 1
        if j2 >= nlat:
            break
        var i = 0
        while i < ilg:
            ccr[i] = grid[j1 * ilg + i] * ovim
            cci[i] = grid[j2 * ilg + i] * ovim
            i += 1
        sfft_complex(-1, ccr, cci, chr, chi)
        # mode 0
        ap_re[0 * nlat + j1] = 2.0 * chr[0]
        ap_re[0 * nlat + j2] = 2.0 * chi[0]
        ap_im[0 * nlat + j1] = 0.0
        ap_im[0 * nlat + j2] = 0.0
        var m = 2
        while m <= lm:
            # 1-based M → 0-based m-1; conjugate index ILG+2-M → ilg+1-m (0-based ilg+1-m)
            var idx = m - 1
            var cidx = ilg + 1 - m  # Fortran ILG+2-M with 1-based → (ilg+2-m)-1 = ilg+1-m
            ap_re[idx * nlat + j1] = chr[idx] + chr[cidx]
            ap_im[idx * nlat + j1] = chi[idx] - chi[cidx]
            ap_re[idx * nlat + j2] = chi[idx] + chi[cidx]
            ap_im[idx * nlat + j2] = -chr[idx] + chr[cidx]
            m += 1
        j1 += 2

    # Legendre analysis
    var m = 1
    while m <= lm:
        var nli = lsr1[m]
        var nlf = lsr1[m + 1] - 1
        var nld = nlf - nli + 1
        var acc_re = List[Float64]()
        var acc_im = List[Float64]()
        var n = 0
        while n < nld:
            acc_re.append(0.0)
            acc_im.append(0.0)
            n += 1
        var jj = 0
        while jj < ilath:
            var j_s = jj
            var j_n = nlat - 1 - jj
            var a1ms = ap_re[(m - 1) * nlat + j_s] * weight[j_s]
            var a2ms = ap_im[(m - 1) * nlat + j_s] * weight[j_s]
            var a1mn = ap_re[(m - 1) * nlat + j_n] * weight[j_n]
            var a2mn = ap_im[(m - 1) * nlat + j_n] * weight[j_n]
            var s = -1.0
            n = 0
            while n < nld:
                s = -s
                var pn1 = p[jj * la + (nli - 1 + n)]
                acc_re[n] = acc_re[n] + (a1ms + s * a1mn) * pn1
                acc_im[n] = acc_im[n] + (a2ms + s * a2mn) * pn1
                n += 1
            jj += 1
        n = 0
        while n < nld:
            var ix = 2 * (nli - 1 + n)
            spec[ix] = acc_re[n]
            spec[ix + 1] = acc_im[n]
            n += 1
        m += 1


def cofg_kind0(
    ilg: Int,
    nlat: Int,
    lr: Int,
    lm: Int,
    lsr1: List[Int],
    spec: List[Float64],
    p: List[Float64],
    mut grid: List[Float64],
) raises:
    """Synthesis ``COFG`` KIND=0."""
    var la = lsr1[lm + 1] - 1
    var ilath = nlat // 2
    grid.clear()
    for _ in range(ilg * nlat):
        grid.append(0.0)

    var ap_re = List[Float64]()
    var ap_im = List[Float64]()
    for _ in range(lm * nlat):
        ap_re.append(0.0)
        ap_im.append(0.0)

    var jj = 0
    while jj < ilath:
        var j_s = jj
        var j_n = nlat - 1 - jj
        var m = 1
        while m <= lm:
            var s = -1.0
            # determine last coefficient symmetry
            var n = lsr1[m]
            while n <= lsr1[m + 1]:
                s = -s
                n += 1
            var a1ms = 0.0
            var a2ms = 0.0
            var a1mn = 0.0
            var a2mn = 0.0
            n = lsr1[m + 1] - 1
            while n >= lsr1[m]:
                s = -s
                var re = spec[2 * (n - 1)]
                var im = spec[2 * (n - 1) + 1]
                var pn = p[jj * la + (n - 1)]
                a1ms = a1ms + re * pn
                a2ms = a2ms + im * pn
                a1mn = a1mn + re * pn * s
                a2mn = a2mn + im * pn * s
                n -= 1
            ap_re[(m - 1) * nlat + j_s] = a1ms
            ap_im[(m - 1) * nlat + j_s] = a2ms
            ap_re[(m - 1) * nlat + j_n] = a1mn
            ap_im[(m - 1) * nlat + j_n] = a2mn
            m += 1
        jj += 1

    var ccr = List[Float64]()
    var cci = List[Float64]()
    var chr = List[Float64]()
    var chi = List[Float64]()
    for _ in range(ilg):
        ccr.append(0.0)
        cci.append(0.0)

    var j1 = 0
    while j1 < nlat:
        var j2 = j1 + 1
        if j2 >= nlat:
            break
        var i = 0
        while i < ilg:
            ccr[i] = 0.0
            cci[i] = 0.0
            i += 1
        ccr[0] = ap_re[0 * nlat + j1]
        cci[0] = ap_re[0 * nlat + j2]
        var m = 2
        while m <= lm:
            var idx = m - 1
            var cidx = ilg + 1 - m
            ccr[idx] = ap_re[idx * nlat + j1] - ap_im[idx * nlat + j2]
            cci[idx] = ap_im[idx * nlat + j1] + ap_re[idx * nlat + j2]
            ccr[cidx] = ap_re[idx * nlat + j1] + ap_im[idx * nlat + j2]
            cci[cidx] = -ap_im[idx * nlat + j1] + ap_re[idx * nlat + j2]
            m += 1
        sfft_complex(+1, ccr, cci, chr, chi)
        i = 0
        while i < ilg:
            grid[j1 * ilg + i] = chr[i]
            grid[j2 * ilg + i] = chi[i]
            i += 1
        j1 += 2


def spectral_ggacof(field: PythonObject, nmax_obj: PythonObject) raises -> PythonObject:
    """Gaussian ``(nlat, nlon)`` → packed SPEC; returns ``(packed, lr, lm)``."""
    var np = Python.import_module("numpy")
    var f = ensure_float64_contig(field)
    var shape = f.shape
    var nlat = Int(py=shape[0])
    var nlon = Int(py=shape[1])
    if nlon % 2 != 0:
        raise Error("ggacof: nlon must be even")
    var nmax = Int(py=nmax_obj)
    if nmax < 0:
        nmax = min(nlat - 1, nlon // 2 - 1)
    nmax = min(nmax, min(nlat - 1, nlon // 2 - 1))
    if nmax < 1:
        raise Error("ggacof: nmax too small for grid")
    var lr = nmax + 1
    var lm = lr
    var lsr1 = List[Int]()
    var lsr2 = List[Int]()
    var la = dimgt2_triangular(lr, lm, lsr1, lsr2)
    var sinlat = List[Float64]()
    var weight = List[Float64]()
    var p = List[Float64]()
    _build_p_table(nlat, lr, lm, lsr1, lsr2, sinlat, weight, p)

    # Contiguous (nlat, nlon) C-order → treat as row-major lat,lon
    var flat = np.ascontiguousarray(f.reshape(nlat, nlon), dtype=np.float64)
    var pg = ptr_f64(flat)
    var spec = List[Float64]()
    gcof_kind0(nlon, nlat, lr, lm, lsr1, pg, p, weight, spec)

    var out = np.empty(2 * la, dtype=np.float64)
    var po = ptr_f64(out)
    var i = 0
    while i < 2 * la:
        po[i] = spec[i]
        i += 1
    var pack = Python.evaluate("lambda p, lr, lm: (p, int(lr), int(lm))")
    return pack(out, lr, lm)


def spectral_cofagg(
    packed: PythonObject,
    nlat_obj: PythonObject,
    nlon_obj: PythonObject,
    lr_obj: PythonObject,
    lm_obj: PythonObject,
) raises -> PythonObject:
    """Packed SPEC → Gaussian ``(nlat, nlon)``."""
    var np = Python.import_module("numpy")
    var nlat = Int(py=nlat_obj)
    var nlon = Int(py=nlon_obj)
    var lr = Int(py=lr_obj)
    var lm = Int(py=lm_obj)
    if nlon % 2 != 0:
        raise Error("cofagg: nlon must be even")
    var aa = ensure_float64_contig(packed)
    var la = _triangular_la(lr, lm)
    if numpy_size(aa) != 2 * la:
        raise Error("cofagg: packed size != 2*LA")
    var lsr1 = List[Int]()
    var lsr2 = List[Int]()
    _ = dimgt2_triangular(lr, lm, lsr1, lsr2)
    var sinlat = List[Float64]()
    var weight = List[Float64]()
    var p = List[Float64]()
    _build_p_table(nlat, lr, lm, lsr1, lsr2, sinlat, weight, p)

    var spec = List[Float64]()
    var pa = ptr_f64(aa)
    var i = 0
    while i < 2 * la:
        spec.append(pa[i])
        i += 1
    var grid = List[Float64]()
    cofg_kind0(nlon, nlat, lr, lm, lsr1, spec, p, grid)
    var out = np.empty(nlat * nlon, dtype=np.float64)
    var po = ptr_f64(out)
    i = 0
    while i < nlat * nlon:
        po[i] = grid[i]
        i += 1
    return out.reshape(nlat, nlon)
