"""boreal.stat — dataset statistics for CMC FST workflows.

Canonical consumer of ``boreal.io.open_fst`` cubes (alongside aether / boreal.postproc).
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from boreal.stat.metrics import PairMetrics, pair_metrics, timed_pair
from boreal.stat.stats import FieldStats, PairStats, field_stats, fststats, pair_stats

__all__ = [
    "FieldStats",
    "PairMetrics",
    "PairStats",
    "__version__",
    "field_stats",
    "fststats",
    "pair_metrics",
    "pair_stats",
    "timed_pair",
]

try:
    __version__ = version("boreal-stat")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "2026.12.0"
