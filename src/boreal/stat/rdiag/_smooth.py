"""NumPy geographical smoother (legacy: smooth).

Reference / fallback for parity tests. Production ``rdiag.grid.smooth_grid``
uses Mojo packed ``[in | out]`` (``rdiag_core.smooth_grid``). Dual-``ptr_f64``
debug kernel: ``rdiag_core.smooth_grid_mojo_ptrs`` — see
``docs/devlog/2026-07-29-pointer-reductions.md``.
"""

from __future__ import annotations

import numpy as np


def smooth_grid_numpy(
    field: np.ndarray,
    *,
    geom: float = 0.0,
    normalize: bool = False,
    periodic: bool = True,
) -> np.ndarray:
    f = np.ascontiguousarray(field, dtype=np.float64)
    if f.ndim < 2:
        raise ValueError("smooth_grid needs at least (nlat, nlon)")
    nlat, nlon = int(f.shape[-2]), int(f.shape[-1])
    if nlat < 3 or nlon < 3:
        raise ValueError("smooth_grid needs nlat>=3 and nlon>=3")
    g = 1.0 if float(geom) != 0.0 else 0.0
    wrap = bool(periodic)
    leading = int(f.size) // (nlat * nlon)
    flat = f.reshape(leading, nlat, nlon)
    out = np.empty_like(flat)
    if normalize:
        if wrap:
            inv_c = inv_e = 1.0 / (4.0 + 2.0 * g)
            inv_i = 1.0 / (5.0 + 4.0 * g)
        else:
            inv_c = 1.0 / (2.0 + 2.0 * g)
            inv_e = 1.0 / (4.0 + 2.0 * g)
            inv_i = 1.0 / (5.0 + 4.0 * g)
    else:
        inv_c = inv_e = inv_i = 1.0

    for L in range(leading):
        gin = flat[L]
        gout = out[L]
        if wrap:
            gout[0, 0] = (gin[0, -1] + gin[0, 0] + gin[0, 1] + gin[1, 0] + g * (gin[1, -1] + gin[1, 1])) * inv_c
            gout[0, -1] = (gin[0, -2] + gin[0, -1] + gin[0, 0] + gin[1, -1] + g * (gin[1, -2] + gin[1, 0])) * inv_c
            gout[-1, 0] = (gin[-1, -1] + gin[-1, 0] + gin[-1, 1] + gin[-2, 0] + g * (gin[-2, -1] + gin[-2, 1])) * inv_c
            gout[-1, -1] = (
                gin[-1, -2] + gin[-1, -1] + gin[-1, 0] + gin[-2, -1] + g * (gin[-2, -2] + gin[-2, 0])
            ) * inv_c
        else:
            gout[0, 0] = (gin[0, 0] + gin[0, 1] + g * (gin[1, 0] + gin[1, 1])) * inv_c
            gout[0, -1] = (gin[0, -2] + gin[0, -1] + g * (gin[1, -2] + gin[1, -1])) * inv_c
            gout[-1, 0] = (gin[-1, 0] + gin[-1, 1] + g * (gin[-2, 0] + gin[-2, 1])) * inv_c
            gout[-1, -1] = (gin[-1, -2] + gin[-1, -1] + g * (gin[-2, -2] + gin[-2, -1])) * inv_c

        for i in range(1, nlon - 1):
            gout[0, i] = (
                gin[0, i - 1] + gin[0, i] + gin[0, i + 1] + gin[1, i] + g * (gin[1, i - 1] + gin[1, i + 1])
            ) * inv_e
            gout[-1, i] = (
                gin[-1, i - 1] + gin[-1, i] + gin[-1, i + 1] + gin[-2, i] + g * (gin[-2, i - 1] + gin[-2, i + 1])
            ) * inv_e

        for j in range(1, nlat - 1):
            if wrap:
                gout[j, 0] = (
                    gin[j - 1, 0]
                    + gin[j, -1]
                    + gin[j, 0]
                    + gin[j, 1]
                    + gin[j + 1, 0]
                    + g * (gin[j - 1, -1] + gin[j - 1, 1] + gin[j + 1, -1] + gin[j + 1, 1])
                ) * inv_i
                gout[j, -1] = (
                    gin[j - 1, -1]
                    + gin[j, -2]
                    + gin[j, -1]
                    + gin[j, 0]
                    + gin[j + 1, -1]
                    + g * (gin[j - 1, -2] + gin[j - 1, 0] + gin[j + 1, -2] + gin[j + 1, 0])
                ) * inv_i
            else:
                gout[j, 0] = (
                    gin[j - 1, 0] + gin[j, 0] + gin[j, 1] + gin[j + 1, 0] + g * (gin[j - 1, 1] + gin[j + 1, 1])
                ) * inv_i
                gout[j, -1] = (
                    gin[j - 1, -1] + gin[j, -2] + gin[j, -1] + gin[j + 1, -1] + g * (gin[j - 1, -2] + gin[j + 1, -2])
                ) * inv_i
            for i in range(1, nlon - 1):
                gout[j, i] = (
                    gin[j - 1, i]
                    + gin[j, i - 1]
                    + gin[j, i]
                    + gin[j, i + 1]
                    + gin[j + 1, i]
                    + g * (gin[j - 1, i - 1] + gin[j - 1, i + 1] + gin[j + 1, i - 1] + gin[j + 1, i + 1])
                ) * inv_i
    return out.reshape(f.shape)
