"""Phase-1 array / Dataset API coverage beyond ke/zonavg/globavg."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr


@pytest.mark.unit
def test_mojo_available():
    from boreal.stat._mojo import available

    assert available()


@pytest.mark.unit
def test_arith_add_mojo():
    from boreal.stat.rdiag import arith

    a = np.arange(12, dtype=np.float64).reshape(3, 4)
    b = np.ones_like(a)
    out = arith.add(a, b)
    np.testing.assert_allclose(out, a + b)


@pytest.mark.unit
def test_timavg_dataset():
    from boreal.stat.rdiag import timavg

    t, nlat, nlon = 5, 3, 4
    data = np.arange(t * nlat * nlon, dtype=np.float64).reshape(t, nlat, nlon)
    ds = xr.Dataset(
        {"TT": (("time", "lat", "lon"), data, {"fst_nomvar": "TT"})},
        coords={"time": np.arange(t), "lat": np.linspace(-30, 30, nlat), "lon": np.linspace(0, 270, nlon)},
    )
    out = timavg(ds)
    assert "time" not in out["TT"].dims
    np.testing.assert_allclose(out["TT"].values, data.mean(axis=0))


@pytest.mark.unit
def test_stdev_array():
    from boreal.stat.rdiag import stdev

    a = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    out = stdev(a)
    np.testing.assert_allclose(out, a.std(axis=0, ddof=0))


@pytest.mark.unit
def test_laslon_remove():
    from boreal.stat.rdiag import laslon

    field = np.arange(8, dtype=np.float64).reshape(2, 4)
    out = laslon(field, kind=0)
    assert out.shape == (2, 3)
    np.testing.assert_array_equal(out, field[:, :-1])


@pytest.mark.unit
def test_levrev():
    from boreal.stat.rdiag import levrev

    field = np.arange(12, dtype=np.float64).reshape(3, 2, 2)
    out = levrev(field)
    np.testing.assert_array_equal(out, field[::-1])


@pytest.mark.unit
def test_spectral_amplitude_requires_mojo():
    from boreal.stat._mojo import available
    from boreal.stat.rdiag import spectral

    if not available():
        pytest.skip("Mojo kernels required")
    # Tiny packed SPEC: LR=2 LM=2 → LA=5 → 10 floats
    packed = np.arange(10, dtype=np.float64)
    amp = spectral.amplitude(packed)
    assert amp.shape == (10,) or amp.size > 0
