"""xarray compare adapters over pair_stats."""

from __future__ import annotations

from collections.abc import Sequence

from boreal.stat.stats import PairStats, pair_stats


def compare_dataarrays(a, b, *, mask=None) -> PairStats:
    import numpy as np

    return pair_stats(np.asarray(a), np.asarray(b), mask=mask)


def compare_datasets(ds1, ds2, vars: Sequence[str] | None = None, **thresh) -> dict:
    names = list(vars) if vars is not None else [v for v in ds1.data_vars if v in ds2]
    report = {}
    for name in names:
        st = compare_dataarrays(ds1[name], ds2[name])
        ok = True
        if "e_max" in thresh and st.e_max > thresh["e_max"]:
            ok = False
        report[name] = {"stats": st, "ok": ok}
    return report
