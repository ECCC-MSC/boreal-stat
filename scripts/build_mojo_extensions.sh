#!/usr/bin/env bash
# Build Python-loadable Mojo extensions (cmcstat_kernels.so + cmc_io_stat_metrics.so).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${ROOT}/src"
# shellcheck source=lib_mojo_isa.sh
source "${ROOT}/scripts/lib_mojo_isa.sh"

if [[ -z "${CONDA_PREFIX:-}" ]]; then
  if [[ -d "${ROOT}/.pixi/envs/dev" ]]; then
    export CONDA_PREFIX="${ROOT}/.pixi/envs/dev"
  elif [[ -d "${ROOT}/.pixi/envs/packaging" ]]; then
    export CONDA_PREFIX="${ROOT}/.pixi/envs/packaging"
  elif [[ -d "${ROOT}/.pixi/envs/default" ]]; then
    export CONDA_PREFIX="${ROOT}/.pixi/envs/default"
  fi
fi
if [[ -f "${CONDA_PREFIX:-}/etc/conda/activate.d/10-activate-max.sh" ]]; then
  # shellcheck disable=SC1091
  source "${CONDA_PREFIX}/etc/conda/activate.d/10-activate-max.sh"
fi

MOJO_BIN="${MOJO_BIN:-}"
if [[ -z "${MOJO_BIN}" ]]; then
  if command -v mojo >/dev/null 2>&1; then
    MOJO_BIN="$(command -v mojo)"
  elif [[ -x "${ROOT}/.pixi/envs/dev/bin/mojo" ]]; then
    MOJO_BIN="${ROOT}/.pixi/envs/dev/bin/mojo"
  elif [[ -x "${ROOT}/.pixi/envs/packaging/bin/mojo" ]]; then
    MOJO_BIN="${ROOT}/.pixi/envs/packaging/bin/mojo"
  elif [[ -x "${ROOT}/.pixi/envs/default/bin/mojo" ]]; then
    MOJO_BIN="${ROOT}/.pixi/envs/default/bin/mojo"
  fi
fi

if [[ -z "${MOJO_BIN}" || ! -x "${MOJO_BIN}" ]]; then
  echo "build_mojo_extensions: mojo not found (set MOJO_BIN or run pixi install)" >&2
  exit 1
fi

echo "Building Mojo shared libs"
echo "  mojo: $("${MOJO_BIN}" --version 2>/dev/null | head -1 || true)"
echo "  target-cpu: ${MOJO_TARGET_CPU}"

SO="${SRC}/cmcstat_kernels.so"
"${MOJO_BIN}" build --target-cpu "${MOJO_TARGET_CPU}" \
  "${SRC}/cmcstat_kernels.mojo" \
  --emit shared-lib -o "${SO}" \
  -I "${SRC}"
ls -la "${SO}"
cmcstat_assert_no_avx512 "${SO}"
cmcstat_assert_ldd_ok "${SO}"
cmcstat_strip_mojo_rpath "${SO}"

METRICS_SO="${SRC}/cmc_io_stat_metrics.so"
"${MOJO_BIN}" build --target-cpu "${MOJO_TARGET_CPU}" \
  "${SRC}/cmc_io_stat_metrics.mojo" \
  --emit shared-lib -o "${METRICS_SO}" \
  -I "${SRC}"
ls -la "${METRICS_SO}"
cmcstat_assert_no_avx512 "${METRICS_SO}"
cmcstat_assert_ldd_ok "${METRICS_SO}"
cmcstat_strip_mojo_rpath "${METRICS_SO}"

echo "OK: Mojo extensions built (${MOJO_TARGET_CPU})"
