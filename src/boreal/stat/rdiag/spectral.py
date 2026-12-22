"""Spectral coefficient ops (legacy spamp / spreim / spgdev / spnegm / …).

Arrays are interleaved float64 ``(re, im)`` pairs (classic SPEC packing).
Triangular truncation helpers assume ``KTR=2``, global ``KIND=0``
(``lr`` = length of first row, ``lm`` = number of spectral rows).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from boreal.stat.rdiag._mojo import _core


def _as_f64(a: Any) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


def triangular_la(lr: int, lm: int) -> int:
    """Complex-word count for triangular truncation (``KIND=0``)."""
    if lr < 1 or lm < 1 or lr < lm:
        raise ValueError("need lr >= lm >= 1")
    return lm * lr - lm * (lm - 1) // 2


def amplitude(a: Any) -> np.ndarray:
    """``|z|`` in real slot, imag → 0 (legacy: spamp)."""
    return np.asarray(_core.spectral_amplitude(_as_f64(a)))


def separate_reim(a: Any) -> tuple[np.ndarray, np.ndarray]:
    """``Y = Re(X)``, ``Z = Im(X)`` as packed fields (legacy: spreim)."""
    stacked = np.asarray(_core.spectral_separate_reim(_as_f64(a)))
    return stacked[0], stacked[1]


def zero_mean(a: Any) -> np.ndarray:
    """Zero spectral mean coefficient (legacy: spgdev)."""
    return np.asarray(_core.spectral_zero_mean(_as_f64(a)))


def neg_m(a: Any, lr: int, lm: int) -> np.ndarray:
    """``(-1)^m`` × conjugate per m-column (legacy: spnegm)."""
    return np.asarray(_core.spectral_neg_m(_as_f64(a), int(lr), int(lm)))


def calpha(lr: int, lm: int) -> np.ndarray:
    """Packed ``cmplx(n(n+1), 0)`` (legacy: spcalpa)."""
    return np.asarray(_core.spectral_calpha(int(lr), int(lm)))


def laplacian(a: Any, lr: int, lm: int, earth_radius: float = 6_370_000.0) -> np.ndarray:
    """``F *= -n(n+1)/a²`` (legacy: spdlsq; also ``splapl``).

    Classic ``splapl`` hard-codes ``CONST=-2.46351e-14`` (≈ ``-1/a²`` with
    ``a≈6371223``); default ``a=6.37e6`` matches ``spdlsq`` and agrees with
    ``splapl`` to ~1e-14 on T799.
    """
    return np.asarray(_core.spectral_laplacian(_as_f64(a), int(lr), int(lm), float(earth_radius)))


def inv_laplacian(a: Any, lr: int, lm: int, a_squared: float = 4.059244e13) -> np.ndarray:
    """``F *= a²/(n(n+1))``; mean → 0 (legacy: splinv)."""
    return np.asarray(_core.spectral_inv_laplacian(_as_f64(a), int(lr), int(lm), float(a_squared)))


def sum_over_m(a: Any, lr: int, lm: int) -> np.ndarray:
    """Sum complex coeffs over ``m`` → length ``2*lr`` packed (legacy: spcsum N / SPECTRA)."""
    return np.asarray(_core.spectral_sum_over_m(_as_f64(a), int(lr), int(lm)))


def sum_over_n(a: Any, lr: int, lm: int) -> np.ndarray:
    """Sum complex coeffs over ``n`` → length ``2*lm`` packed (legacy: spcsum M)."""
    return np.asarray(_core.spectral_sum_over_n(_as_f64(a), int(lr), int(lm)))


def flux(a: Any, lr: int, lm: int, *, kind: str = "N") -> np.ndarray:
    """Spectral m- or n-flux cross-section (legacy: ``spflux``).

    Cumulative real flux from complex SPECTRA sums, reversed for ZXLOOK order.
    ``kind`` is ``\"N\"`` (default) or ``\"M\"``.
    """
    k = str(kind).strip().upper()[:1]
    if k == "N":
        s = unpack_complex(sum_over_m(a, lr, lm))
        out = np.zeros(int(lr), dtype=np.complex128)
        for n in range(1, int(lr)):
            out[n] = out[n - 1] - s[n]
    elif k == "M":
        s = unpack_complex(sum_over_n(a, lr, lm))
        out = np.zeros(int(lm), dtype=np.complex128)
        for m in range(1, int(lm)):
            out[m] = out[m - 1] - s[m - 1]
    else:
        raise ValueError(f"flux: kind must be 'N' or 'M', got {kind!r}")
    return np.ascontiguousarray(np.real(out[::-1]), dtype=np.float64)


def log_slope(
    a: Any,
    lr: int,
    lm: int,
    ki: int,
    kt: int,
    *,
    kind: str = "N",
    weight: bool = False,
) -> float:
    """Log-log slope of |SPECTRA sum| over wavenumber ``[ki, kt]`` (legacy: ``spslope``).

    ``kind`` is ``\"N\"`` or ``\"M\"``. ``weight`` applies rhomboidal N-space
    triangular equivalence (classic ``WEIGHT='W'``); ignored for triangular.
    """
    k = str(kind).strip().upper()[:1]
    lr_i, lm_i = int(lr), int(lm)
    if k == "N":
        s = unpack_complex(sum_over_m(a, lr_i, lm_i))
        nmax = lr_i - 1
        if weight:
            # Rhomboidal only in classic; triangular KTR=2 skips this.
            pass
    elif k == "M":
        s = unpack_complex(sum_over_n(a, lr_i, lm_i))
        nmax = lm_i - 1
    else:
        raise ValueError(f"log_slope: kind must be 'N' or 'M', got {kind!r}")
    ki_i, kt_i = int(ki), int(kt)
    nk = kt_i - ki_i + 1
    if nk <= 1 or kt_i > nmax:
        raise ValueError(f"log_slope: bad interval [{ki_i}, {kt_i}] (nmax={nmax})")
    # Classic: for K in [KI,KT] use ABS(SUM(K+1)) → 0-based s[K].
    ks = np.arange(ki_i, kt_i + 1, dtype=np.float64)
    ys = np.abs(s[ki_i : kt_i + 1])
    if np.any(ys <= 0.0):
        raise ValueError("log_slope: non-positive |sum| in interval")
    lx = np.log(ks)
    ly = np.log(ys)
    aa = float(np.sum(lx * ly))
    bb = float(np.sum(lx))
    cc = float(np.sum(ly))
    dd = float(np.sum(lx * lx))
    return (nk * aa - bb * cc) / (nk * dd - bb * bb)


def density_product(a: Any, b: Any, lr: int, lm: int) -> np.ndarray:
    """``a * conj(b)`` with m=0 real × ½ (legacy: spcdns)."""
    return np.asarray(_core.spectral_density_product(_as_f64(a), _as_f64(b), int(lr), int(lm)))


def power_by_degree(a: Any, lr: int, lm: int) -> np.ndarray:
    """``E(n) = Σ_m |F|²`` with m=0 × ½ (spcsum / ``*_harmon.txt`` convention)."""
    return np.asarray(_core.spectral_power_by_degree(_as_f64(a), int(lr), int(lm)))


def reduce_resolution(a: Any, lr_in: int, lm_in: int, lr_out: int, lm_out: int) -> np.ndarray:
    """Lower triangular truncation subset (legacy: spresol, KIND=0)."""
    return np.asarray(_core.spectral_reduce_resolution(_as_f64(a), int(lr_in), int(lm_in), int(lr_out), int(lm_out)))


def smooth(a: Any, lr: int, lm: int, n0: int = 0, r: float = 2.0) -> np.ndarray:
    """Sardeshmukh–Hoskins smoother ``exp(-(n(n+1)/(N0(N0+1)))^R)`` (legacy: spsmoo).

    ``n0 ≤ 0`` → ``N0 = LR - 1``; ``r == 0`` → ``R = 2`` (classic defaults).
    """
    return np.asarray(_core.spectral_smooth(_as_f64(a), int(lr), int(lm), int(n0), float(r)))


def dlon(a: Any, lr: int, lm: int) -> np.ndarray:
    """Longitude derivative ``F *= i·m`` (legacy: spdlon)."""
    return np.asarray(_core.spectral_dlon(_as_f64(a), int(lr), int(lm)))


def dlat(a: Any, lr: int, lm: int) -> np.ndarray:
    """``cos(φ)·∂/∂φ``; output ``LR' = LR+1`` (legacy: spdlat).

    Mojo Kubota recurrence with packed ``[EPSILON|SPEC|out]`` buffer.
    """
    return np.asarray(_core.spectral_dlat(_as_f64(a), int(lr), int(lm)))


def zonal_dev(a: Any, lr: int, lm: int) -> np.ndarray:
    """Zero m=0 spectral row (legacy: spzdev)."""
    return np.asarray(_core.spectral_zonal_dev(_as_f64(a), int(lr), int(lm)))


def leith_dissipation(
    lr: int,
    lm: int,
    nstar: int,
    eta3: float = 1.0,
    *,
    retain_negative: bool = False,
) -> np.ndarray:
    """Leith dissipation ``cmplx(L(n),0)`` (legacy: spldiss).

    ``retain_negative=False`` → incomplete LEITH (``TEST=0``);
    ``True`` → full ELEITH piecewise (``TEST≠0``).
    """
    return np.asarray(_core.spectral_leith(int(lr), int(lm), int(nstar), float(eta3), int(retain_negative)))


def scale(a: Any, factor: float) -> np.ndarray:
    """Multiply packed SPEC by a real scalar (legacy: spzxmlt level factor)."""
    return np.asarray(_core.spectral_scale(_as_f64(a), float(factor)))


def blow_split(a: Any, lr: int, lm: int) -> tuple[np.ndarray, np.ndarray]:
    """Global → (sym, anti) hemi SPEC (legacy: ``spblow`` KIND=0)."""
    from boreal.stat.rdiag._spectral_blow import blow_split as _blow_split

    return _blow_split(_as_f64(a), int(lr), int(lm))


def blow_expand(a: Any, lr: int, lm: int, kind: int) -> np.ndarray:
    """Hemi → global SPEC (legacy: ``spblow`` KIND≠0; sign selects parity)."""
    from boreal.stat.rdiag._spectral_blow import blow_expand as _blow_expand

    return _blow_expand(_as_f64(a), int(lr), int(lm), int(kind))


def pack_complex(z: Any) -> np.ndarray:
    """``complex128`` / array → interleaved float64 SPEC packing."""
    z = np.asarray(z, dtype=np.complex128).ravel()
    out = np.empty(z.size * 2, dtype=np.float64)
    out[0::2] = z.real
    out[1::2] = z.imag
    return out


def unpack_complex(packed: Any) -> np.ndarray:
    """Interleaved float64 → ``complex128``."""
    p = _as_f64(packed).ravel()
    if p.size % 2:
        raise ValueError("packed size must be even")
    return p[0::2] + 1j * p[1::2]


def phi_to_temp(
    phi: Any,
    phis: Any,
    sf: Any,
    *,
    rgas: float = 287.04,
) -> np.ndarray:
    """Spectral Φ → T on half-levels (legacy: ``ctemps`` / ``TFGZ``).

    ``phi`` shape ``(la, nlev)`` complex128; ``phis`` length ``la``;
    ``sf`` length ``nlev`` with ``sf[l]=ln(σ_{l+1}/σ_l)``, ``sf[-1]=ln(1/σ_N)``.
    Returns complex128 ``(la, nlev)``.
    """
    phi_c = np.asarray(phi, dtype=np.complex128)
    if phi_c.ndim != 2:
        raise ValueError("phi must be (la, nlev)")
    la, nlev = phi_c.shape
    ph = np.asarray(phis, dtype=np.complex128).ravel()
    if ph.size != la:
        raise ValueError("phis length must equal la")
    s = np.asarray(sf, dtype=np.float64).ravel()
    if s.size != nlev:
        raise ValueError("sf length must equal nlev")
    t = np.empty((la, nlev), dtype=np.complex128)
    for lev in range(nlev - 1):
        deni = 1.0 / (float(rgas) * float(s[lev]))
        t[:, lev] = (phi_c[:, lev] - phi_c[:, lev + 1]) * deni
    deni = 1.0 / (float(rgas) * float(s[nlev - 1]))
    t[:, nlev - 1] = (phi_c[:, nlev - 1] - ph) * deni
    return t


def ggacof(field: Any, *, nmax: int | None = None) -> tuple[np.ndarray, int, int]:
    """Gaussian ``(nlat, nlon)`` → packed SPEC (Mojo RPN-ALF; legacy: ggacof)."""
    nm = -1 if nmax is None else int(nmax)
    packed, lr, lm = _core.spectral_ggacof(np.ascontiguousarray(field, dtype=np.float64), nm)
    return np.asarray(packed, dtype=np.float64), int(lr), int(lm)


def cofagg(packed: Any, nlat: int, nlon: int, lr: int, lm: int) -> np.ndarray:
    """Packed SPEC → Gaussian grid (Mojo RPN-ALF; legacy: cofagg)."""
    return np.asarray(
        _core.spectral_cofagg(_as_f64(packed), int(nlat), int(nlon), int(lr), int(lm)),
        dtype=np.float64,
    )


def winds_from_qd(q: Any, d: Any, lr: int, lm: int) -> tuple[np.ndarray, np.ndarray]:
    """Spectral Q,D → model U,V (legacy: ``cwinds`` / ``QDAWG2``).

    Inputs packed length ``2*LA``; outputs each ``2*(LA+LM)`` (``LR' = LR+1``).
    """
    u, v = _core.spectral_winds_from_qd(_as_f64(q), _as_f64(d), int(lr), int(lm))
    return np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)


def qd_from_winds(u: Any, v: Any, *, nmax: int | None = None) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Gaussian model U,V → spectral Q,D (legacy: ``gwtqd`` / ``GWAQD``, KUV=0).

    Grids ``(nlat, nlon)``; returns ``(q, d, lr, lm)`` packed ``2*LA``.
    """
    nm = -1 if nmax is None else int(nmax)
    q, d, lr, lm = _core.spectral_qd_from_winds(
        np.ascontiguousarray(u, dtype=np.float64),
        np.ascontiguousarray(v, dtype=np.float64),
        nm,
    )
    return (
        np.asarray(q, dtype=np.float64),
        np.asarray(d, dtype=np.float64),
        int(lr),
        int(lm),
    )


def v_dot_grad_x(
    u: Any,
    v: Any,
    x: Any,
    nlat: int,
    nlon: int,
    lr: int,
    lm: int,
) -> np.ndarray:
    """Spectral V·∇X (legacy: ``spvdgx`` / ``SPVD``).

    ``u,v`` packed ``2*(LA+LM)``; ``x`` packed ``2*LA``; returns packed ``2*LA``.
    """
    return np.asarray(
        _core.spectral_v_dot_grad_x(
            _as_f64(u),
            _as_f64(v),
            _as_f64(x),
            int(nlat),
            int(nlon),
            int(lr),
            int(lm),
        ),
        dtype=np.float64,
    )
