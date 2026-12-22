# boreal-stat parity and speed scoreboard

Mojo kernels in `boreal.stat.rdiag` vs classic **`r.diag`** (Fortran/C).
Source ledger: [`inspiration/r.diag/docs/Mojo_vs_rdiag.md`](../inspiration/r.diag/docs/Mojo_vs_rdiag.md).

- **Host:** `a-compute-node`
- **Parity gate:** `rtol=0.0001, atol=0.001`
- **OK:** 47/47 · **bit-identical** (`max|Δ|=0`): 15

Tolerances: [TOLERANCES.md](TOLERANCES.md). Speed buckets: [SPEEDUPS.md](SPEEDUPS.md).
Regenerate: `pixi run scorecard`.

| Op | Legacy | max\|Δ\| | Match | Speedup wall | Speedup kernel | OK |
|----|--------|---------|-------|-------------:|---------------:|:--:|
| `add` | `add` | 1.526e-05 | allclose rtol=0.0001 atol=0.001 | 85.4× | 34.2× | yes |
| `sub` | `sub` | 1.526e-05 | allclose rtol=0.0001 atol=0.001 | 65.9× | n/a (I/O-bound) | yes |
| `mlt` | `mlt` | 1.209e-04 | allclose rtol=0.0001 atol=0.001 | 101× | 25.2× | yes |
| `div` | `div` | 1.268e-05 | allclose rtol=0.0001 atol=0.001 | 81.7× | n/a (I/O-bound) | yes |
| `square` | `square` | 3.906e-03 | allclose rtol=0.0001 atol=0.001 | 156× | n/a (I/O-bound) | yes |
| `modulus` | `modulus` | 0 | bit-identical | 162× | n/a (I/O-bound) | yes |
| `timavg` | `timavg` | 1.526e-05 | allclose rtol=0.0001 atol=0.001 | 14.6× | n/a (I/O-bound) | yes |
| `timmax` | `timmax` | 0 | bit-identical | 13.8× | n/a (I/O-bound) | yes |
| `timmin` | `timmin` | 0 | bit-identical | 19.6× | 4.9× | yes |
| `inttim` | `inttim` | 1.953e-03 | allclose rtol=0.0001 atol=0.001 | 8× | n/a (I/O-bound) | yes |
| `dertim` | `dertim` | 0 | bit-identical | 19.3× | 6.4× | yes |
| `stdev` | `stdev -def` | 2.384e-07 | allclose rtol=0.0001 atol=0.001 | 23.5× | 9.4× | yes |
| `timdev` | `timdev` | 0 | bit-identical | 10.9× | 3.6× | yes |
| `rmax` | `rmax` | 0 | bit-identical | 85.6× | 42.8× | yes |
| `rmin` | `rmin` | 0 | bit-identical | 48× | 24× | yes |
| `vminmax` | `vminmax -kind MAX` | 0 | bit-identical | 23.3× | n/a (I/O-bound) | yes |
| `psmlt` | `psmlt` | 1.526e-05 | allclose rtol=0.0001 atol=0.001 | 12× | n/a (I/O-bound) | yes |
| `psdiv` | `psdiv` | 1.526e-05 | allclose rtol=0.0001 atol=0.001 | 24.5× | n/a (I/O-bound) | yes |
| `gadd` | `gadd` | 1.526e-05 | allclose rtol=0.0001 atol=0.001 | 21.1× | n/a (I/O-bound) | yes |
| `gmlt` | `gmlt` | 1.526e-05 | allclose rtol=0.0001 atol=0.001 | 20.9× | n/a (I/O-bound) | yes |
| `gdiv` | `gdiv` | 1.526e-05 | allclose rtol=0.0001 atol=0.001 | 37.8× | 9.4× | yes |
| `zonavg` | `zonavg` | 1.511e-05 | allclose rtol=0.0001 atol=0.001 | 112× | n/a (I/O-bound) | yes |
| `globavg` | `globavg -def` | 1.685e-02 | allclose rtol=0.0001 atol=0.001 | 147× | n/a (I/O-bound) | yes |
| `ke` | `kef` | 3.007e-05 | allclose rtol=0.0001 atol=0.001 | 251× | 62.8× | yes |
| `laslon` | `laslon -kind 0` | 0 | bit-identical | 107× | n/a (I/O-bound) | yes |
| `transpos` | `transpos` | 0 | bit-identical | 104× | n/a (I/O-bound) | yes |
| `smooth` | `smooth -def` | 5.493e-05 | allclose rtol=0.0001 atol=0.001 | 39.9× | n/a (I/O-bound) | yes |
| `levrev` | `levrev` | 0 | bit-identical | 33.1× | n/a (I/O-bound) | yes |
| `gptavt` | `gptavt` | 6.126e-05 | allclose rtol=0.0001 atol=0.001 | 69.9× | n/a (I/O-bound) | yes |
| `shiftf` | `shiftf -delt 1` | 0 | bit-identical | 9.6× | n/a (I/O-bound) | yes |
| `spamp` | `spamp` | 5.551e-17 | allclose rtol=0.0001 atol=0.001 | 30.5× | n/a (I/O-bound) | yes |
| `spgdev` | `spgdev` | 0 | bit-identical | 51.6× | n/a (I/O-bound) | yes |
| `spdlsq` | `spdlsq` | 5.146e-18 | allclose rtol=0.0001 atol=0.001 | 63.1× | 21× | yes |
| `splinv` | `splinv` | 2.246e+06 | allclose rtol=0.0001 atol=0.001 | 42× | n/a (I/O-bound) | yes |
| `spnegm` | `spnegm` | 5.513e-07 | allclose rtol=0.0001 atol=0.001 | 40.3× | 13.4× | yes |
| `spcalpa` | `spcalpa` | 0 | bit-identical | 40.6× | n/a (I/O-bound) | yes |
| `power_n` | `spcsum/harmon` | 1.385e-05 | allclose rtol=0.0001 atol=0.001 | n/a | n/a | yes |
| `spresol` | `spresol T42` | 5.513e-07 | allclose rtol=0.0001 atol=0.001 | 353× | n/a (I/O-bound) | yes |
| `spsmoo` | `spsmoo N0=42` | 1.016e-06 | allclose rtol=0.0001 atol=0.001 | 15.3× | 7.6× | yes |
| `spdlon` | `spdlon` | 8.706e-08 | allclose rtol=0.0001 atol=0.001 | 77.6× | 25.9× | yes |
| `spdlat` | `spdlat` | 9.617e-07 | allclose rtol=0.0001 atol=0.001 | 8.2× | 4.1× | yes |
| `spzdev` | `spzdev` | 0 | bit-identical | 50.2× | n/a (I/O-bound) | yes |
| `spldiss` | `spldiss N*=15` | 1.189e-03 | allclose rtol=0.0001 atol=0.001 | 47.2× | 15.7× | yes |
| `ggacof` | `ggacof T799` | 1.972e-11 | allclose rtol=0.0001 atol=0.001 | 1.5× | 1.5× | yes |
| `gwtqd` | `gwtqd T799` | 2.286e-05 | allclose rtol=0.0001 atol=0.001 | 1.5× | 1.4× | yes |
| `cwinds` | `cwinds T799` | 1.388e-17 | allclose rtol=0.0001 atol=0.001 | 3.7× | 1.8× | yes |
| `spvdgx` | `spvdgx T42` | 1.786e-05 | allclose rtol=0.0001 atol=0.001 | 4.2× | 1.4× | yes |

