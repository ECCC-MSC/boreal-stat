"""Deprecated import path. Use ``boreal.stat``."""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import warnings

_OLD = "cmc_io_stat"
_NEW = "boreal.stat"

warnings.warn(
    "cmc_io_stat is deprecated and will be removed; use boreal.stat",
    DeprecationWarning,
    stacklevel=2,
)


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, real: str) -> None:
        self.real = real

    def create_module(self, spec):
        return importlib.import_module(self.real)

    def exec_module(self, module) -> None:
        return None


class _AliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if not fullname.startswith(_OLD + "."):
            return None
        # cmc_io_stat.cli -> boreal.stat.cli ; other submodules map the same way.
        real = _NEW + fullname[len(_OLD) :]
        real_spec = importlib.util.find_spec(real)
        if real_spec is None or real_spec.loader is None:
            return None
        is_pkg = real_spec.submodule_search_locations is not None
        return importlib.machinery.ModuleSpec(
            fullname,
            _AliasLoader(real),
            origin=getattr(real_spec, "origin", None),
            is_package=is_pkg,
        )


sys.meta_path.insert(0, _AliasFinder())
_real = importlib.import_module(_NEW)
globals().update({k: getattr(_real, k) for k in dir(_real) if not k.startswith("__") or k == "__version__"})
__all__ = list(getattr(_real, "__all__", ()))
__version__ = getattr(_real, "__version__", None)
