# boreal.stat

![boreal.stat](boreal-stat-logo.png)

Statistical and diagnostic calculations on CF xarray Datasets from
[boreal-io](boreal-io).
Upstream kernels: [docs/INSPIRATION.md](docs/INSPIRATION.md).

```text
FST ──► boreal.io.open_fst ──► Dataset
                              ├── aether      (regrid / interp)
                              ├── boreal.postproc (meteo)
                              └── boreal.stat     (stats / r.diag)
```

**Owns:** field/pair stats + Phase-1 r.diag array/Dataset kernels (arith, time,
stats, grid reductions, spectral KIND=0).  
**Does not own:** FST I/O (boreal-io), remaps/geometry (aether), Spooki meteo plugins
(boreal-postproc).

## Install

Developer checkout:

```bash
# Optional: . scripts/site_env.sh && . r.load.dot "$PIXI_SSM"
pixi install -e dev
pixi run -e dev build-mojo-ext   # cmcstat_kernels.so
```

Consumer install, once published:

```bash
pixi add -c conda-forge -c https://conda.modular.com/max-nightly boreal-stat
```

Import: **`boreal.stat`**. Distro name: **boreal-stat**. Mojo/MAX lockstep with
boreal-postproc / boreal-io / aether (`26.7.0.dev2026100406` / `1.2.0.dev2026100406`).

## Quick start

```python
from boreal.io import open_fst
from boreal.stat.rdiag import ke, globavg, timavg, zonavg

ds = open_fst(path)[0]          # always list[Dataset]
kinetic_energy = ke(ds)         # DataArray 0.5*(U²+V²)
print(globavg(kinetic_energy))  # area-weighted if areacell present on ds
```

### Phase-1 public surface

| Layer | API |
|-------|-----|
| Dataset helpers | `ke`/`kef`, `zonavg`, `meriavg`, `globavg`, `timavg`/`timmax`/`timmin`, `stdev`, `laslon`, `levrev`, `transpose` |
| Array modules | `boreal.stat.rdiag.arith` / `time` / `stats` / `grid` / `spectral` / `zx` / `matrix` / `complex_ops` |
| Metrics | `field_stats`, `pair_stats`, `pair_metrics` |

Mojo extension: `cmcstat_kernels` (hatch `.so`; NumPy fallback for a small Dataset subset).
Spectral ops require Mojo.

### Deferred (not G1)

EOF/MEM/filters, spectral KIND≠0, classic file multiplexing (use boreal-io),
vertical remaps / Spooki meteo (aether / boreal-postproc).

## Scorecard

Mojo vs classic `r.diag` validations and speedups:

```bash
pixi run scorecard           # docs/ + out/scorecard/  (needs inspiration/r.diag ledger)
pixi run publish-scorecard   # → ~/public_html/boreal-stat-scorecard/
```

Published: the project documentation site  
In-repo: [docs/SCOREBOARD.md](docs/SCOREBOARD.md), [docs/SPEEDUPS.md](docs/SPEEDUPS.md),
[docs/TOLERANCES.md](docs/TOLERANCES.md). Goal: [docs/implementation/goal-g1-productize-rdiag.md](docs/implementation/goal-g1-productize-rdiag.md).

## License

LGPL-3.0-or-later — see [LICENSE](LICENSE).

Mojo and MAX (Modular) are proprietary runtimes; their terms are separate from
this package license. Building or running Mojo kernels requires a
Modular-compatible install (for example the max-nightly conda channel).

## Packaging / CI

See [PACKAGING.md](PACKAGING.md). Stages: lint → test → conda_build → conda_test →
conda_publish (prod channel + fortiers). CalVer tags `vYYYY.M.N`.

