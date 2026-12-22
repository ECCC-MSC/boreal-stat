#!/usr/bin/env bash
# Upload boreal-stat .conda artifacts to the fortiers channel on anaconda.org.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=env_common.sh
source "${ROOT}/scripts/conda/env_common.sh"
# shellcheck source=load_ci_secrets.sh
source "${ROOT}/scripts/conda/load_ci_secrets.sh"

OWNER="${CMC_STAT_FORTIERS_OWNER:-fortiers}"
CHANNEL="${CMC_STAT_FORTIERS_CHANNEL:-}"
API_KEY="${ANACONDA_API_KEY:-${CMC_STAT_ANACONDA_API_KEY:-}}"
FORCE="${CMC_STAT_FORTIERS_FORCE:-}"

read -r -a CMC_STAT_PKG_PREFIXES_ARR <<< "${CMC_STAT_PKG_PREFIXES}"

rattler_upload() {
  if command -v rattler-build >/dev/null 2>&1; then
    rattler-build upload anaconda "$@"
  else
    pixi run -e packaging rattler-build upload anaconda "$@"
  fi
}

if [[ -z "${API_KEY}" ]]; then
  if [[ "${CMC_STAT_UPLOAD_FORTIERS_REQUIRED:-0}" == "1" ]]; then
    echo "ANACONDA_API_KEY (or CMC_STAT_ANACONDA_API_KEY) required for fortiers upload" >&2
    exit 1
  fi
  echo "SKIP fortiers upload: ANACONDA_API_KEY not set"
  exit 0
fi

export ANACONDA_API_KEY="${API_KEY}"

upload_args=(-v -o "${OWNER}")
if [[ -n "${CHANNEL}" ]]; then
  upload_args+=(-c "${CHANNEL}")
fi
if [[ "${FORCE}" == "1" ]]; then
  upload_args+=(-f)
fi

echo "Uploading boreal-stat packages -> anaconda.org/${OWNER}"
[[ -n "${CHANNEL}" ]] && echo "  label: ${CHANNEL}"
echo "  source: ${CMC_STAT_CONDA_OUTPUT}"

uploaded=0
for subdir in linux-64 noarch; do
  src="${CMC_STAT_CONDA_OUTPUT}/${subdir}"
  [[ -d "${src}" ]] || continue
  for prefix in "${CMC_STAT_PKG_PREFIXES_ARR[@]}"; do
    shopt -s nullglob
    for artifact in "${src}/${prefix}"-*.conda; do
      name=$(basename "${artifact}")
      echo "  ${subdir}: ${name}"
      if rattler_upload "${upload_args[@]}" "${artifact}"; then
        uploaded=$((uploaded + 1))
      else
        echo "  WARN: fortiers upload failed for ${name} (use CMC_STAT_FORTIERS_FORCE=1 to replace)" >&2
      fi
    done
    shopt -u nullglob
  done
done

if [[ "${uploaded}" -eq 0 ]]; then
  echo "No boreal-stat .conda packages uploaded from ${CMC_STAT_CONDA_OUTPUT}" >&2
  if [[ "${CMC_STAT_UPLOAD_FORTIERS_REQUIRED:-0}" == "1" ]]; then
    exit 1
  fi
  exit 0
fi

echo "Uploaded ${uploaded} package(s) to https://anaconda.org/${OWNER}"
