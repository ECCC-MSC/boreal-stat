"""Hemi SPEC packing helpers (legacy ``spblow``); no SciPy."""

from __future__ import annotations

import numpy as np


def _unpack_cplx(packed: np.ndarray) -> np.ndarray:
    p = np.ascontiguousarray(packed, dtype=np.float64).ravel()
    return p[0::2] + 1j * p[1::2]


def _pack_cplx(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.complex128).ravel()
    out = np.empty(z.size * 2, dtype=np.float64)
    out[0::2] = z.real
    out[1::2] = z.imag
    return out


def _lsr_triangular(lr: int, lm: int, kind: int = 0) -> tuple[np.ndarray, int]:
    """1-based ``LSR(1,1:lm+1)`` and ``LA`` for triangular truncation (``DIMGT2``)."""
    lsr = np.zeros(lm + 2, dtype=np.int64)
    lsr[1] = 1
    if kind == 0:
        for m in range(2, lm + 2):
            lsr[m] = lsr[m - 1] + lr - (m - 2)
    else:
        lsr[2] = lr + 1
        for m in range(3, lm + 2):
            add = (lr - m + 3) // 2 if kind > 0 else (lr - m + 2) // 2
            lsr[m] = lsr[m - 1] + add
    return lsr, int(lsr[lm + 1] - 1)


def blow_split(packed: np.ndarray, lr: int, lm: int) -> tuple[np.ndarray, np.ndarray]:
    """Global → (symmetric, anti-symmetric) hemi SPEC (legacy: ``spblow`` KIND=0)."""
    z = _unpack_cplx(packed)
    lsr_in, la_in = _lsr_triangular(lr, lm, 0)
    if z.size != la_in:
        raise ValueError(f"blow_split: expected LA={la_in}, got {z.size}")
    lsr1, la1 = _lsr_triangular(lr, lm, +1)
    lsr2, la2 = _lsr_triangular(lr, lm, -1)
    out1 = np.zeros(la1, dtype=np.complex128)
    out2 = np.zeros(la2, dtype=np.complex128)
    for n in range(1, lr + 1, 2):
        out1[n - 1] = z[n - 1]
    for n in range(2, lr + 1, 2):
        out2[n - 1] = z[n - 1]
    for m in range(2, lm + 1):
        nlin = int(lsr_in[m])
        nlo1 = int(lsr1[m])
        len1 = int(lsr1[m + 1] - lsr1[m])
        for n in range(0, len1, 2):
            out1[nlo1 + n - 1] = z[nlin + 2 * n - 1]
        nlo2 = int(lsr2[m])
        len2 = int(lsr2[m + 1] - lsr2[m])
        for n in range(0, len2, 2):
            out2[nlo2 + n - 1] = z[nlin + 2 * n]
    return _pack_cplx(out1), _pack_cplx(out2)


def blow_expand(packed: np.ndarray, lr: int, lm: int, kind: int) -> np.ndarray:
    """Hemi → global SPEC (legacy: ``spblow`` KIND≠0)."""
    if kind == 0:
        raise ValueError("blow_expand: kind must be ≠0 (use blow_split for KIND=0)")
    z = _unpack_cplx(packed)
    lsr_in, la_in = _lsr_triangular(lr, lm, kind)
    if z.size != la_in:
        raise ValueError(f"blow_expand: expected LA={la_in}, got {z.size}")
    lsr_out, la_out = _lsr_triangular(lr, lm, 0)
    out = np.zeros(la_out, dtype=np.complex128)
    out[:lr] = z[:lr]
    for m in range(2, lm + 1):
        nlin = int(lsr_in[m])
        leni = int(lsr_in[m + 1] - lsr_in[m])
        nlo1 = int(lsr_out[m])
        if kind < 0:
            nlo1 = nlo1 + 1
        for n in range(0, leni, 2):
            out[nlo1 + 2 * n - 1] = z[nlin + n - 1]
    return _pack_cplx(out)
