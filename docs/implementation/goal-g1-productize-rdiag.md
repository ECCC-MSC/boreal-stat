# Goal G1: productize Phase-1 r.diag

**Branch:** `goal/g1-productize-rdiag`

Goal-mode objective:

> Drive every G1 milestone below to done until boreal-stat ships on the sibling Mojo/MAX lockstep with hatch `.so` kernels, Dataset-facing Phase-1 API coverage for scoreboard-green ops, and lint→test→conda_build→conda_test→conda_publish CI matching boreal-postproc. Do not reimplement boreal-io I/O or aether remaps. Do not chase the ~199-item full r.diag checklist.

Predecessor: Mojo kernels under `mojo/` (~124 exports); scoreboard **47/47 OK** in [SCOREBOARD.md](SCOREBOARD.md). Inspiration parity tree: `inspiration/r.diag` (untracked nested clone).

**Starting tip:** sibling pins MAX `==26.7.0.dev2026100406`, Mojo `==1.2.0.dev2026100406`, pixi SSM `pixi_0.75.0_all`. Template: `a site-local path`.

## 0. Current status (live — update after every step)

_Last update: 2026-10-05 (G1.6 close). Branch `goal/g1-productize-rdiag`._

| Milestone | State | Next action |
|-----------|-------|-------------|
| G1.0 baseline + goal file | **done** | — |
| G1.1 pixi/MAX/Mojo lockstep | **done** | pins in `pixi.lock` |
| G1.2 relocate Mojo layout | **done** | `cmcstat_kernels.so` + ISA checks |
| G1.3 Dataset API surface | **done** | timavg/stdev/laslon/levrev/transpose + tests |
| G1.4 packaging + Makefile | **done** | conda kit adapted |
| G1.5 CI pipeline | **done** | lint→test→conda_* in `.gitlab-ci.yml` |
| G1.6 close | **done** | conda-build + conda-test green |

**Evidence:**

- Scoreboard: **47/47 OK** (unchanged ledger).
- `pixi run -e dev lint` clean; `pixi run -e dev test` → **20 passed**.
- `mojo-check` → `mojo ok True`.
- `make conda-build` → `boreal-stat-*.conda` with `cmcstat_kernels.so`.
- `make conda-test` (TMPDIR under `$HOME/tmp`) → **3 passed / 0 failed** (import + Mojo load + pytest).
- No product edits under boreal-io or aether.

## 1. Objective and scope

### In scope

| Work | Notes |
|------|-------|
| MAX/Mojo/python pins | Exact lockstep with boreal-postproc / boreal-io / aether |
| Mojo relocate | JIT `mojo/rdiag*` → hatch `cmcstat_kernels.so` (`x86-64-v3`, strip RPATH, no AVX-512) |
| Unify metrics Mojo | Same build script also builds `cmc_io_stat_metrics.so` |
| Phase-1 Dataset API | Public wrappers beyond `ke`/`zonavg`/`meriavg`/`globavg` |
| NumPy fallback | Keep for Dataset-facing subset; require Mojo for spectral |
| CI + conda publish | Mirror postproc: the internal conda channel + fortiers; CalVer `vYYYY.M.N` |
| Scorecard | Keep regenerating from ledger; document `inspiration/r.diag` dependency |

### Out of scope (do not attack in G1)

| Class | Owner |
|-------|-------|
| FST/BURP codecs, `open_fst`/`write_fst`, select/zap/mask, `ci_fstcomp` | **boreal-io** — import only |
| Horizontal/vertical remaps, `grtyp` geometry, `stenfilt`, cut/merge | **aether** — optional import only |
| Spooki thermo/wind/CAPE plugins, vertical meteo remaps | **boreal-postproc** |
| Classic file/label multiplexing, shell companions | Deferred (use boreal-io) |
| EOF/MEM/filters/hypothesis tests (checklist §G bulk) | Follow-on goal |
| Spectral KIND≠0, `-kuv`/LWBW, `zxwave` | Follow-on goal |
| Reimplementing `pair_metrics` / `cmcio.xarray` compare | Stay in cmc-io; keep `cmc_io_stat` shim thin |

## 2. Ownership

| Concern | Where |
|---------|-------|
| r.diag array kernels + Dataset wrappers | this repo `src/boreal/stat/`, `src/cmcstat_kernels.mojo`, `src/cmcstat_kernel_parts/` |
| Field/pair stats, transitional `cmc_io_stat` | this repo; soft-dep from boreal.io fstcomp |
| Cube I/O, `attach_cell_measures`, `horizontal_dims` | import `boreal.io` |
| Remap before diagnostics | optional `import aether` — never fork grid handlers |
| Publish channels / CalVer / ISA policy | copy postproc conventions |

Hard rules:

- No `fstpy` / `spookipy` / `librmn` in `src/`.
- Do not edit boreal-io or aether product code for this goal.
- Mojo: unified `{imm}`/`{mut}`/`{var}` closures; no `@parameter`.
- Always `mojo build --target-cpu x86-64-v3`; assert no AVX-512; `patchelf --remove-rpath`.
- Conda only for product publish (no PyPI). Tags: `/^v20\d{2}\.\d+\.\d+$/`.

## 3. Environment

```bash
. r.load.dot "${PIXI_SSM:-}"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
cd ""
```

Pins: `max ==26.7.0.dev2026100406`, `mojo ==1.2.0.dev2026100406`, `python >=3.12,<3.14`.

## 4. Layout (after G1.2)

```text
src/cmcstat_kernels.mojo
src/cmcstat_kernel_parts/
src/boreal/stat/_mojo/loader.py
scripts/build_mojo_extensions.sh
scripts/lib_mojo_isa.sh
scripts/conda/*.sh
conda-recipe/recipe.yaml.jinja
.gitlab-ci.yml
```

Old `mojo/` tree is gitignored (superseded).

## 5. Milestones and gates

### G1.0 — Baseline + goal file — **done**

- [x] Goal MD; branch `goal/g1-productize-rdiag`.
- [x] Baseline scoreboard 47/47 recorded.

### G1.1 — Pixi / MAX / Mojo lockstep — **done**

- [x] Pixi in `pyproject.toml`; standalone `pixi.toml` removed.
- [x] Locked mojo/max in `pixi.lock`.
- [x] Tasks `test` / `lint` / `build-mojo-ext`.

### G1.2 — Relocate Mojo — **done**

- [x] `cmcstat_kernels.so` with `x86-64-v3`, no zmm, RPATH stripped.
- [x] Loader prefers `.so`; `ke` uses Mojo.
- [x] `parallelize` API updated for Mojo 1.2 (no `@parameter` / `parallelize[fn]`).

### G1.3 — Phase-1 Dataset API — **done**

- [x] `timavg` / `timmax` / `timmin` / `stdev` / `laslon` / `levrev` / `transpose`.
- [x] `tests/test_rdiag_phase1.py`; README Phase-1 vs deferred.

### G1.4 — Packaging — **done**

- [x] `make conda-build` ships loadable `cmcstat_kernels.so`.
- [x] Note: do not gitignore `core*` (would drop `core.mojo`).

### G1.5 — CI — **done**

- [x] Stages lint → test → conda_build → conda_test → conda_publish.
- [x] Tag rule `/^v20\d{2}\.\d+\.\d+$/`.

### G1.6 — Close — **done**

- [x] All milestones done; no boreal-io/aether product changes.
- [x] Ready for CalVer tag when user asks to release.

## 6. Progress ledger

| Date | Milestone | Evidence |
|------|-----------|----------|
| 2026-10-05 | plan / G1.0 | Phase-1 productize + sibling `.so` layout |
| 2026-10-05 | G1.1–G1.6 | lockstep pins; Mojo relocate; Dataset API; conda+CI green |

## 7. Explicit non-goals reminder

Do not open boreal-io or aether MRs for this goal. Import `boreal.io.open_fst` / cell measures; call `aether` only if a test needs remap. Vertical/meteo r.diag leftovers stay deferred to postproc or a later boreal-stat goal.
