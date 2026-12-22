---
name: boreal-stat
description: Field and pair statistics and r.diag-style diagnostics on CF xarray datasets from boreal-io. Not FST I/O and not regridding.
---

# boreal-stat

Statistical and diagnostic calculations on CF datasets. Import `boreal.stat`. Distro name `boreal-stat`.

Does **not** open FST (boreal-io), regrid (aether), or run Spooki plugins (boreal-postproc).

## Install

```bash
pixi install -e dev
pixi run -e dev build-mojo-ext
```

## Common jobs

```python
from boreal.io import open_fst
from boreal.stat.rdiag import ke, globavg

ds = open_fst(["/path/to/file.std"])[0]
kinetic = ke(ds)
print(globavg(kinetic))
```

```python
from boreal.stat import field_stats, pair_stats

field_stats(ds["TT"])
pair_stats(ds["TT"], other["TT"])
```

## Non-goals

No spectral KIND other than the phase-1 kernels documented in the README. No vertical remaps.
