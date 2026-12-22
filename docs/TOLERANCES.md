# boreal-stat numerical tolerances

Policy for Mojo / NumPy vs classic `r.diag` and unit parity.

## Classic bench (scoreboard)

- Gate recorded in ledger: `rtol=0.0001, atol=0.001`
- Defaults used by scorecard writer: `rtol=0.0001`, `atol=0.001`
- Pass bar is **tolerant allclose** on decoded float fields, not bitwise equality
- **bit-identical** in the scorecard means measured `max|Δ| = 0` (still OK under the gate)

## Unit / Mojo-only parity

- Inspiration helpers default: `rtol=1e-12`, `atol=1e-12`

## Pair / fstcomp metrics (`boreal.stat.pair_stats`)

- Typical fstcomp-style thresholds: `e_max=1e-4`, `|c_cor−1|` via `e_c_cor=1e-5`

Regenerate scorecard pages: `pixi run scorecard`.

