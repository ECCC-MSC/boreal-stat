# Inspiration

Gitignored clones under `inspiration/` (do not commit). The package is `boreal-stat` (`boreal.stat`). `import cmcstat` and `import cmc_io_stat` are deprecation shims.

## Upstream trees

| Tree | Role |
|------|------|
| `inspiration/r.diag` | Fortran/C r.diag. Remote `RPN-SI/r.diag`, branch **`mojo`**. This is the only inspiration clone. |

## Clone notes

Scorecard ledger: `inspiration/r.diag/docs/Mojo_vs_rdiag.md` (see [SCOREBOARD.md](SCOREBOARD.md)). Phase-1 ops are arith, time averages, grid reductions, and spectral KIND=0. EOF / MEM / other spectral kinds stay deferred.

Mojo modules stay named `cmcstat_kernels` and `cmcstat_kernel_parts` so the wheel-root import does not move.

## Suite siblings

FST I/O is boreal-io. Remaps are aether. Spooki meteorology is boreal-postproc. This package does not import librmn, fstpy, or spookipy.
