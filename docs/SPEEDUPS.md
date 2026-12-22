# boreal-stat speedups vs classic `r.diag`

**Speedup wall** = `r.diag_wall / mojo_kernel`. **Speedup kernel** = `max(0, wall − rcopy_io) / mojo_kernel`.

Buckets match boreal-postproc `SPEEDUPS.md`. Regenerate: `pixi run scorecard`.

## Speedup wall

### 50x+ — >= 50x faster

- `spresol` — **353×**
- `ke` — **251×**
- `modulus` — **162×**
- `square` — **156×**
- `globavg` — **147×**
- `zonavg` — **112×**
- `laslon` — **107×**
- `transpos` — **104×**
- `mlt` — **101×**
- `rmax` — **85.6×**
- `add` — **85.4×**
- `div` — **81.7×**
- `spdlon` — **77.6×**
- `gptavt` — **69.9×**
- `sub` — **65.9×**
- `spdlsq` — **63.1×**
- `spgdev` — **51.6×**
- `spzdev` — **50.2×**

### 10x+ — 10-50x faster

- `rmin` — **48×**
- `spldiss` — **47.2×**
- `splinv` — **42×**
- `spcalpa` — **40.6×**
- `spnegm` — **40.3×**
- `smooth` — **39.9×**
- `gdiv` — **37.8×**
- `levrev` — **33.1×**
- `spamp` — **30.5×**
- `psdiv` — **24.5×**
- `stdev` — **23.5×**
- `vminmax` — **23.3×**
- `gadd` — **21.1×**
- `gmlt` — **20.9×**
- `timmin` — **19.6×**
- `dertim` — **19.3×**
- `spsmoo` — **15.3×**
- `timavg` — **14.6×**
- `timmax` — **13.8×**
- `psmlt` — **12×**
- `timdev` — **10.9×**

### 2x+ — 2-10x faster

- `shiftf` — **9.6×**
- `spdlat` — **8.2×**
- `inttim` — **8×**
- `spvdgx` — **4.2×**
- `cwinds` — **3.7×**

### on par — within 2x

- `ggacof` — **1.5×**
- `gwtqd` — **1.5×**

### 2x- — 2-10x slower

_none_

### 10x- — 10-50x slower

_none_

### 50x- — >= 50x slower

_none_

## Speedup kernel

### 50x+ — >= 50x faster

- `ke` — **62.8×**

### 10x+ — 10-50x faster

- `rmax` — **42.8×**
- `add` — **34.2×**
- `spdlon` — **25.9×**
- `mlt` — **25.2×**
- `rmin` — **24×**
- `spdlsq` — **21×**
- `spldiss` — **15.7×**
- `spnegm` — **13.4×**

### 2x+ — 2-10x faster

- `stdev` — **9.4×**
- `gdiv` — **9.4×**
- `spsmoo` — **7.6×**
- `dertim` — **6.4×**
- `timmin` — **4.9×**
- `spdlat` — **4.1×**
- `timdev` — **3.6×**

### on par — within 2x

- `cwinds` — **1.8×**
- `ggacof` — **1.5×**
- `gwtqd` — **1.4×**
- `spvdgx` — **1.4×**

### 2x- — 2-10x slower

_none_

### 10x- — 10-50x slower

_none_

### 50x- — >= 50x slower

_none_

## Kernel n/a (I/O-bound)

- `sub`
- `div`
- `square`
- `modulus`
- `timavg`
- `timmax`
- `inttim`
- `vminmax`
- `psmlt`
- `psdiv`
- `gadd`
- `gmlt`
- `zonavg`
- `globavg`
- `laslon`
- `transpos`
- `smooth`
- `levrev`
- `gptavt`
- `shiftf`
- `spamp`
- `spgdev`
- `splinv`
- `spcalpa`
- `spresol`
- `spzdev`

