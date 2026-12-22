#!/usr/bin/env bash
# Install boreal-stat from indexed build/channel via pixi; run non-site7/non-georef tests.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=env_common.sh
source "${ROOT}/scripts/conda/env_common.sh"

ensure_pixi_ci
conda_ci_channel_args

FAIL=0
PASS=0
log_pass() { echo "PASS: $*"; PASS=$((PASS + 1)); }
log_fail() { echo "FAIL: $*"; FAIL=$((FAIL + 1)); }

if ! ls "${CMC_STAT_CONDA_OUTPUT}/linux-64"/boreal-stat-*.conda &>/dev/null 2>&1; then
  echo "No boreal-stat conda packages built under ${CMC_STAT_CONDA_OUTPUT}/linux-64" >&2
  exit 1
fi
if [[ ! -f "${CMC_STAT_CONDA_OUTPUT}/linux-64/repodata.json" ]]; then
  echo "Missing repodata.json; run index_channel before conda-test" >&2
  exit 1
fi

unset LD_LIBRARY_PATH
pixi_conda_test_cleanup_all

for py in ${CMC_STAT_PYTHON_VERSIONS}; do
  echo "=== Python ${py} (pixi) ==="
  work=$(pixi_conda_test_workdir "${py}")

  write_pixi_conda_test_manifest "${work}" "${py}" \
    'max = "==26.8.0.dev2026111105"' \
    'numpy = ">=1.26"' \
    'xarray = ">=2024.1"' \
    'pyyaml = ">=6"' \
    'pip = "*"' \
    'pytest = "*"' \
    "$(pixi_conda_test_pkg_dep "${py}")"

  if ! pixi_conda_test_install "${work}"; then
    log_fail "pixi install python=${py} (max + boreal-stat)"
    pixi_conda_test_cleanup "${work}"
    continue
  fi
  if ! pixi_conda_test_run "${work}" python -m pip install -e "${ROOT}/../boreal-io"; then
    log_fail "pip install boreal-io py${py}"
    pixi_conda_test_cleanup "${work}"
    continue
  fi

  if pixi_conda_test_run "${work}" python -c "import boreal.stat; print(boreal.stat.__version__, boreal.stat.__file__)"; then
    log_pass "import boreal.stat py${py}"
  else
    log_fail "import boreal.stat py${py}"
    pixi_conda_test_cleanup "${work}"
    continue
  fi

  if pixi_conda_test_run "${work}" python -c "
from pathlib import Path
import boreal.stat
import boreal.stat._mojo as m
root = Path(boreal.stat.__file__).resolve().parents[2]
assert (root / 'cmcstat_kernels.mojo').is_file() or (root / 'cmcstat_kernels.so').is_file(), root
ok = m.available()
print('mojo available', ok, 'root', root)
assert ok, 'cmcstat_kernels failed to load from package'
"; then
    log_pass "mojo extension loadable py${py}"
  else
    log_fail "mojo extension loadable py${py}"
  fi

  echo "=== pytest (not site7/georef) python ${py} ==="
  if pixi_conda_test_run "${work}" env -u PYTHONPATH PYTHONNOUSERSITE=1 \
    pytest -vrf -m "not bench" "${ROOT}/tests"; then
    log_pass "pytest unit py${py}"
  else
    log_fail "pytest unit py${py}"
  fi

  pixi_conda_test_cleanup "${work}"
done

echo "=== boreal-stat conda test summary: ${PASS} passed, ${FAIL} failed ==="
[[ "${FAIL}" -eq 0 ]]
