"""Lazy Mojo extension loader — prefer prebuilt ``.so``, else ``mojo.importer``."""

from __future__ import annotations

import importlib
import importlib.util
import logging
import os
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_MOD: Any = None
_TRIED = False
_NAME = "cmcstat_kernels"


def _bundle_dir(name: str) -> Path:
    """Site-packages or ``src/`` holding the top-level Mojo module."""
    here = Path(__file__).resolve()
    for directory in (here.parent, *here.parents):
        if (directory / f"{name}.so").is_file() or (directory / f"{name}.mojo").is_file():
            return directory
        sibling = directory / "src"
        if (sibling / f"{name}.so").is_file() or (sibling / f"{name}.mojo").is_file():
            return sibling
    # src/boreal/stat/_mojo/loader.py -> parents[3] is src/ or site-packages.
    if len(here.parents) > 3:
        return here.parents[3]
    return here.parents[2]


_SRC_DIR = _bundle_dir(_NAME)
# Representative Phase-1 exports (Dataset + spectral).
_EXPORTS = (
    "kinetic_energy",
    "add",
    "zonal_mean",
    "meridional_mean",
    "stdev",
    "mean",
    "spectral_amplitude",
)


def _ensure_runtime_libs() -> None:
    """Resolve KGEN from the active pixi/conda prefix when .so RPATH was stripped."""
    for key in ("CONDA_PREFIX",):
        prefix = os.environ.get(key)
        if not prefix:
            continue
        lib = Path(prefix) / "lib"
        if lib.is_dir():
            cur = os.environ.get("LD_LIBRARY_PATH", "")
            if str(lib) not in cur.split(":"):
                os.environ["LD_LIBRARY_PATH"] = f"{lib}{':' + cur if cur else ''}"


def _ensure_mojo_path() -> None:
    src = str(_SRC_DIR)
    if src not in sys.path:
        sys.path.insert(0, src)


def _try_so(path: Path) -> Any | None:
    if not path.is_file():
        return None
    try:
        spec = importlib.util.spec_from_file_location(_NAME, path)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[_NAME] = mod
        spec.loader.exec_module(mod)
        if all(hasattr(mod, name) for name in _EXPORTS):
            logger.debug("Loaded %s from %s", _NAME, path)
            return mod
        sys.modules.pop(_NAME, None)
    except Exception as exc:
        logger.debug("Skip %s: %s", path, exc)
        sys.modules.pop(_NAME, None)
    return None


def _import_kernels() -> Any:
    _ensure_mojo_path()
    _ensure_runtime_libs()
    so_path = _SRC_DIR / f"{_NAME}.so"
    local = _try_so(so_path)
    if local is not None:
        return local
    if so_path.is_file():
        raise ImportError(f"{_NAME}.so exists but failed to load (check ldd / ISA pin)")
    cache_dir = _SRC_DIR / "__mojocache__"
    if cache_dir.is_dir():
        sos = sorted(
            cache_dir.glob(f"{_NAME}.hash-*.so"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for so in sos:
            mod = _try_so(so)
            if mod is not None:
                return mod
    try:
        mod = importlib.import_module(_NAME)
        if all(hasattr(mod, name) for name in _EXPORTS):
            path = getattr(mod, "__file__", "") or ""
            if path.endswith(".so"):
                logger.debug("Loaded prebuilt %s from %s", _NAME, path)
            return mod
        sys.modules.pop(_NAME, None)
    except Exception as first_exc:
        logger.debug("Prebuilt %s unavailable (%s); trying mojo.importer", _NAME, first_exc)
        sys.modules.pop(_NAME, None)
    sys.modules.pop(_NAME, None)
    import mojo.importer  # noqa: F401

    mod = importlib.import_module(_NAME)
    if not all(hasattr(mod, name) for name in _EXPORTS):
        missing = tuple(n for n in _EXPORTS if not hasattr(mod, n))
        raise ImportError(f"{_NAME} missing exports {missing}")
    return mod


def _load() -> Any:
    global _MOD, _TRIED
    if _TRIED:
        return _MOD
    _TRIED = True
    try:
        _MOD = _import_kernels()
    except Exception as exc:  # pragma: no cover
        logger.debug("Mojo %s unavailable: %s", _NAME, exc)
        _MOD = None
    return _MOD


def available() -> bool:
    mod = _load()
    return mod is not None and all(hasattr(mod, name) for name in _EXPORTS)


def kernels() -> Any | None:
    return _load() if available() else None
