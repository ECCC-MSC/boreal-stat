#!/usr/bin/time python
"""Time boreal.io.open_fst + boreal.stat.rdiag.ke on GDPS prog/pres.

Example (site7 GDPS pressure products)::

    PYTHONPATH=src:../boreal-io \\
      python scripts/bench_gdps_ke.py \\
      gdps_20260519/g1/gridpt.usr/prog/pres/2026081500_000
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from boreal.stat.site_config import join as site_join


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "path",
        nargs="?",
        default=(
            str(
                site_join("ops_suites_root", "gdps_20260519/g1/gridpt.usr/prog/pres/2026081500_000")
                or ".cmc-no-site-root"
            )
        ),
        help="FST file (GDPS prog/pres)",
    )
    p.add_argument(
        "--chunks",
        default="false",
        help='open_fst chunks: false|True|"column"|"record"',
    )
    args = p.parse_args(argv)

    path = Path(args.path)
    if not path.is_file():
        raise SystemExit(f"missing FST: {path}")

    chunks: object
    if args.chunks.lower() in ("false", "eager", "none", "0"):
        chunks = False
    elif args.chunks.lower() in ("true", "1", "column", "auto"):
        chunks = True if args.chunks.lower() in ("true", "1", "auto") else args.chunks
    else:
        chunks = args.chunks

    from boreal.io import open_fst

    from boreal.stat.rdiag import globavg, ke

    print(f"file: {path} ({path.stat().st_size / 1e6:.1f} MB)")
    print(f"chunks={chunks!r}")

    t0 = time.perf_counter()
    dss = open_fst(
        path,
        vars=["UU", "VV"],
        chunks=chunks,
        cell_measures=True,
    )
    t_open = time.perf_counter() - t0
    print(f"open_fst: {len(dss)} cube(s) in {t_open:.3f}s")

    # UU/VV share grid+levels → usually one cube
    for i, ds in enumerate(dss):
        uu = next(v for v in ds.data_vars if ds[v].attrs.get("fst_nomvar") == "UU")
        vv = next(v for v in ds.data_vars if ds[v].attrs.get("fst_nomvar") == "VV")
        print(f"  cube[{i}] dims={dict(ds.sizes)} grtyp={ds.attrs.get('grtyp')} vars={uu}/{vv} shape_u={ds[uu].shape}")

    total_ke = 0.0
    total_glob = 0.0
    for i, ds in enumerate(dss):
        wind_names = [v for v in ds.data_vars if ds[v].attrs.get("fst_nomvar") in ("UU", "VV")]
        t1 = time.perf_counter()
        _ = ds[wind_names].load()
        t_load = time.perf_counter() - t1

        t2 = time.perf_counter()
        kinetic_energy = ke(ds)
        if hasattr(kinetic_energy, "compute"):
            kinetic_energy = kinetic_energy.compute()
        t_ke = time.perf_counter() - t2
        total_ke += t_ke

        t3 = time.perf_counter()
        ds_ke = ds.assign(KE=kinetic_energy)
        gmean = globavg(ds_ke)["KE"]
        # Collapse leftover non-horizontal dims (time / vertical)
        ke_mean = float(np.asarray(gmean).mean())
        t_glob = time.perf_counter() - t3
        total_glob += t_glob

        print(
            f"cube[{i}] load={t_load:.3f}s  ke={t_ke:.3f}s  "
            f"shape={tuple(kinetic_energy.shape)}  "
            f"min={float(kinetic_energy.min()):.4g} max={float(kinetic_energy.max()):.4g}  "
            f"globavg={t_glob:.3f}s mean_KE={ke_mean:.6g}"
        )

    print(
        f"total wall: {t_open + total_ke + total_glob:.3f}s "
        f"(open {t_open:.3f} + ke_all {total_ke:.3f} + globavg_all {total_glob:.3f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
