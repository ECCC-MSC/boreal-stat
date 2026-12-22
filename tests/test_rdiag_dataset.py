"""Synthetic Dataset tests for boreal.stat.rdiag Dataset API."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr


def _wind_cube(*, with_area: bool = True) -> xr.Dataset:
    nlat, nlon = 4, 8
    lat = np.linspace(-60, 60, nlat)
    lon = np.linspace(0, 315, nlon)
    uu = np.ones((nlat, nlon), dtype=np.float64) * 10.0
    vv = np.ones((nlat, nlon), dtype=np.float64) * 0.0
    # Simple band areas (not physical); enough for weighted mean
    area = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None] * 1.0e10, (nlat, nlon)).astype(np.float64)
    coords = {"lat": ("lat", lat), "lon": ("lon", lon)}
    ds = xr.Dataset(
        {
            "WindU": xr.DataArray(
                uu,
                dims=("lat", "lon"),
                coords=coords,
                attrs={"fst_nomvar": "UU", "units": "m s-1"},
            ),
            "WindV": xr.DataArray(
                vv,
                dims=("lat", "lon"),
                coords=coords,
                attrs={"fst_nomvar": "VV", "units": "m s-1"},
            ),
        },
        attrs={"grtyp": "L", "ni": nlon, "nj": nlat},
    )
    if with_area:
        ds["areacell"] = xr.DataArray(
            area,
            dims=("lat", "lon"),
            coords=coords,
            attrs={"standard_name": "cell_area", "units": "m2"},
        )
    return ds


def test_import_boreal_stat():
    import boreal.stat as stat
    from boreal.stat.rdiag import ke

    assert hasattr(stat, "field_stats")
    assert callable(ke)


def test_cmc_io_stat_shim():
    import cmc_io_stat

    assert hasattr(cmc_io_stat, "pair_stats")


def test_ke_dataset():
    from boreal.stat.rdiag import ke

    ds = _wind_cube()
    out = ke(ds)
    assert isinstance(out, xr.DataArray)
    assert out.name == "KE"
    assert out.attrs["fst_nomvar"] == "KE"
    np.testing.assert_allclose(out.values, 0.5 * (10.0**2 + 0.0), rtol=1e-12)


def test_ke_list_singleton():
    from boreal.stat.rdiag import ke

    ds = _wind_cube()
    out = ke([ds])
    assert isinstance(out, xr.DataArray)
    np.testing.assert_allclose(out.values, 50.0)


def test_ke_missing_vv():
    from boreal.stat.rdiag import ke

    ds = _wind_cube()
    ds = ds.drop_vars("WindV")
    with pytest.raises(KeyError, match="VV"):
        ke(ds)


def test_ke_arrays():
    from boreal.stat.rdiag import ke

    u = np.ones((2, 3)) * 2.0
    v = np.ones((2, 3)) * 2.0
    out = ke((u, v))
    np.testing.assert_allclose(out, 4.0)


def test_zonavg_dataset():
    from boreal.stat.rdiag import zonavg

    ds = _wind_cube()
    out = zonavg(ds)
    assert "WindU" in out
    assert "lon" not in out["WindU"].dims
    np.testing.assert_allclose(out["WindU"].values, 10.0)


def test_globavg_areacell():
    from boreal.stat.rdiag import globavg, ke

    ds = _wind_cube(with_area=True)
    ke_da = ke(ds)
    # Attach KE onto ds for areacell weighting path
    ds2 = ds.assign(KE=ke_da)
    out = globavg(ds2)
    assert "KE" in out
    np.testing.assert_allclose(float(out["KE"]), 50.0, rtol=1e-10)


def test_field_stats_dataset():
    from boreal.stat import field_stats

    ds = _wind_cube()
    report = field_stats(ds)
    assert "WindU" in report
    assert report["WindU"].mean == pytest.approx(10.0)


def test_pair_stats():
    from boreal.stat import pair_stats

    a = np.ones((3, 3))
    st = pair_stats(a, a)
    assert st.e_max == 0.0
    assert st.n == 9
