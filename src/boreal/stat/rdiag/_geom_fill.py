"""NumPy helpers for oilfill / flat (legacy geometry fillers)."""

from __future__ import annotations

import numpy as np


def flat_boundary_np(
    field: np.ndarray,
    n_west: int,
    n_east: int,
    n_south: int,
    n_north: int,
) -> np.ndarray:
    """Flatten lateral boundaries (legacy: flat RMDEL*). Trailing (nlat, nlon)."""
    o = np.array(field, dtype=np.float64, copy=True, order="C")
    for j in range(o.shape[-2]):
        if n_west >= 1 and o.shape[-1] >= 2:
            o[..., j, 0] = o[..., j, 1]
        for k in range(2, n_west + 1):
            for i in range(1, min(k, o.shape[-1] - 1)):
                o[..., j, i] = 0.5 * (o[..., j, i - 1] + o[..., j, i + 1])
    for j in range(o.shape[-2]):
        ni = o.shape[-1]
        if n_east >= 1 and ni >= 2:
            o[..., j, ni - 1] = o[..., j, ni - 2]
        for k in range(2, n_east + 1):
            for i in range(max(ni - k, 0), ni - 1):
                o[..., j, i] = 0.5 * (o[..., j, i - 1] + o[..., j, i + 1])
    for i in range(o.shape[-1]):
        if n_south >= 1 and o.shape[-2] >= 2:
            o[..., 0, i] = o[..., 1, i]
        for k in range(2, n_south + 1):
            for j in range(1, min(k, o.shape[-2] - 1)):
                o[..., j, i] = 0.5 * (o[..., j - 1, i] + o[..., j + 1, i])
    for i in range(o.shape[-1]):
        nj = o.shape[-2]
        if n_north >= 1 and nj >= 2:
            o[..., nj - 1, i] = o[..., nj - 2, i]
        for k in range(2, n_north + 1):
            for j in range(max(nj - k, 0), nj - 1):
                o[..., j, i] = 0.5 * (o[..., j - 1, i] + o[..., j + 1, i])
    return o


def oilfill_np(
    field: np.ndarray,
    mask: np.ndarray,
    radius: int = 1,
    periodic_lon: bool = False,
) -> np.ndarray:
    """Fill holes (mask==0) from ≥2 valid neighbors within Chebyshev radius."""
    out = np.array(field, dtype=np.float64, copy=True, order="C")
    valid = np.asarray(mask, dtype=np.float64) != 0.0
    nlat, nlon = out.shape[-2], out.shape[-1]
    lead = int(out.size // (nlat * nlon))
    out2 = out.reshape(lead, nlat, nlon)
    val2 = valid.reshape(lead, nlat, nlon)
    for _ in range(nlat * nlon + 1):
        filled_any = False
        new_vals = out2.copy()
        new_valid = val2.copy()
        for L in range(lead):
            for j in range(nlat):
                for i in range(nlon):
                    if val2[L, j, i]:
                        continue
                    acc = 0.0
                    cnt = 0
                    for dj in range(-radius, radius + 1):
                        jj = j + dj
                        if jj < 0 or jj >= nlat:
                            continue
                        for di in range(-radius, radius + 1):
                            if di == 0 and dj == 0:
                                continue
                            ii = i + di
                            if periodic_lon:
                                ii %= nlon
                            elif ii < 0 or ii >= nlon:
                                continue
                            if val2[L, jj, ii]:
                                acc += out2[L, jj, ii]
                                cnt += 1
                    if cnt >= 2:
                        new_vals[L, j, i] = acc / float(cnt)
                        new_valid[L, j, i] = True
                        filled_any = True
        out2, val2 = new_vals, new_valid
        if not filled_any:
            break
    return out2.reshape(out.shape)
