#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=env_common.sh
source "${ROOT}/scripts/conda/env_common.sh"

cd "${ROOT}"

if git rev-parse --is-inside-work-tree &>/dev/null; then
  git fetch --tags origin 2>/dev/null || git fetch --tags 2>/dev/null || true
  if [[ "$(git rev-parse --is-shallow-repository 2>/dev/null || echo false)" == "true" ]]; then
    git fetch --unshallow 2>/dev/null || true
  fi
fi

rm -rf "${HOME}/.local/share/hatch/env/virtual/boreal-stat" 2>/dev/null || true

if command -v pixi >/dev/null 2>&1; then
  pixi run -e packaging generate-recipe
else
  echo "pixi required to generate conda recipe" >&2
  exit 1
fi

rm -rf "${CMC_STAT_CONDA_OUTPUT}"
mkdir -p "${CMC_STAT_CONDA_OUTPUT}"

export CONDA_OVERRIDE_CUDA="${CONDA_OVERRIDE_CUDA:-}"
export CONDA_OVERRIDE_ARCHSPEC="${CONDA_OVERRIDE_ARCHSPEC:-x86_64}"

conda_ci_channel_args
if [[ -d "${CMC_STAT_PUBLISH_DIR}/linux-64" ]]; then
  CONDA_CI_CHANNEL_ARGS=(-c "${CMC_STAT_PROD_CHANNEL}" "${CONDA_CI_CHANNEL_ARGS[@]}")
fi

echo "Building boreal-stat conda packages -> ${CMC_STAT_CONDA_OUTPUT}"
echo "  channels: ${CONDA_CI_CHANNEL_ARGS[*]}"

if command -v rattler-build >/dev/null 2>&1; then
  rattler-build build \
    --recipe-dir conda-recipe \
    --output-dir "${CMC_STAT_CONDA_OUTPUT}" \
    "${CONDA_CI_CHANNEL_ARGS[@]}" \
    --channel-priority disabled
else
  pixi run -e packaging rattler-build build \
    --recipe-dir conda-recipe \
    --output-dir "${CMC_STAT_CONDA_OUTPUT}" \
    "${CONDA_CI_CHANNEL_ARGS[@]}" \
    --channel-priority disabled
fi

rm -f "${ROOT}/conda-recipe/recipe.yaml"

bash "${ROOT}/scripts/conda/index_channel.sh"
