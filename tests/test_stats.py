"""Unit tests for pair_metrics / pair_stats."""

import numpy as np
import pytest

from boreal.stat import field_stats, pair_metrics, pair_stats


def test_field_stats():
    a = np.arange(12.0).reshape(3, 4)
    s = field_stats(a)
    assert s.min == 0.0
    assert s.max == 11.0
    assert s.count == 12


def test_pair_stats_identical():
    a = np.ones((5, 5))
    st = pair_stats(a, a)
    assert st.e_max == 0.0
    assert st.bias == 0.0
    assert st.n == 25
    assert st.rel_rmse == 0.0


def test_pair_metrics_rmse_and_speedup():
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    b = np.array([1.0, 2.0, 4.0], dtype=np.float32)
    m = pair_metrics(a, b, wall_ms_ours=10.0, wall_ms_legacy=20.0)
    assert m.n == 3
    assert m.e_max == 1.0
    assert m.rmse > 0.0
    assert m.rel_rmse > 0.0
    assert m.speedup == pytest.approx(2.0)
