"""Load Mojo ``cmcstat_kernels`` (re-export for ``boreal.stat.rdiag`` modules)."""

from __future__ import annotations

from boreal.stat._mojo import _core, available, kernels

__all__ = ["_core", "available", "kernels"]
