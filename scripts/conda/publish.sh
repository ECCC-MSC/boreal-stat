#!/usr/bin/env bash
# Merge built boreal-stat .conda artifacts into the shared prod channel and reindex.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=env_common.sh
source "${ROOT}/scripts/conda/env_common.sh"
# shellcheck source=load_ci_secrets.sh
source "${ROOT}/scripts/conda/load_ci_secrets.sh"

# MR / feature branches: fortiers upload only (no prod rsync).
if [[ "${CI_PIPELINE_SOURCE:-}" == "merge_request_event" ]]; then
  export CONDA_PUBLISH_PROD=0
fi

PUBLISH_DIR="${CMC_STAT_PUBLISH_DIR}"
PUBLISH_GROUP="${CMC_STAT_PUBLISH_GROUP}"

read -r -a CMC_STAT_PKG_PREFIXES_ARR <<< "${CMC_STAT_PKG_PREFIXES}"

set_shared_dir() {
  local path owner me
  me="$(whoami)"
  for path in "$@"; do
    owner=$(stat -c '%U' "${path}")
    if [[ "${owner}" == "${me}" ]]; then
      chgrp "${PUBLISH_GROUP}" "${path}"
      chmod g+rwxs "${path}"
      chmod o+rx "${path}"
    else
      echo "  note: ${path} owned by ${owner}; skip dir chgrp/chmod (channel layout managed by ${owner})"
    fi
  done
}

set_shared_file() {
  local me owner path
  me="$(whoami)"
  for path in "$@"; do
    [[ -e "${path}" ]] || continue
    owner=$(stat -c '%U' "${path}")
    if [[ "${owner}" == "${me}" ]]; then
      chgrp "${PUBLISH_GROUP}" "${path}"
      chmod g+rw "${path}"
      chmod o+r "${path}"
    else
      echo "  note: ${path} owned by ${owner}; skip file chgrp/chmod"
    fi
  done
}

if ! ls "${CMC_STAT_CONDA_OUTPUT}/linux-64"/boreal-stat-*.conda &>/dev/null; then
  echo "No boreal-stat packages in ${CMC_STAT_CONDA_OUTPUT}/linux-64" >&2
  exit 1
fi

bash "${ROOT}/scripts/conda/index_channel.sh"

if [[ "${CONDA_PUBLISH_PROD:-1}" == "1" ]]; then
  bash "${ROOT}/scripts/conda/assert_release_version.sh"
  if [[ ! -d "${PUBLISH_DIR}" ]]; then
    echo "Publish root missing or not accessible: ${PUBLISH_DIR}" >&2
    exit 1
  fi

  if ! id -nG "$(whoami)" | tr ' ' '\n' | grep -qx "${PUBLISH_GROUP}"; then
    echo "User $(whoami) is not in group ${PUBLISH_GROUP}; cannot write ${PUBLISH_DIR}." >&2
    echo "  Channel is owned by channel-owner:${PUBLISH_GROUP} (mode 2775)." >&2
    echo "  Use SSH publish instead:  make publish-ssh" >&2
    echo "  (rsync + reindex as ${CMC_STAT_PUBLISH_SSH_TARGET:-<set PUBLISH_SSH_TARGET>})" >&2
    exit 1
  fi

  echo "Publishing boreal-stat packages -> ${PUBLISH_DIR}"
  echo "Runner: $(whoami)  publish group: ${PUBLISH_GROUP}"

  mkdir -p "${PUBLISH_DIR}/linux-64" "${PUBLISH_DIR}/noarch"

  for subdir in linux-64 noarch; do
    src="${CMC_STAT_CONDA_OUTPUT}/${subdir}"
    [[ -d "${src}" ]] || continue
    dest="${PUBLISH_DIR}/${subdir}"
    mkdir -p "${dest}"
    set_shared_dir "${dest}"

    copied=0
    published_files=()
    for prefix in "${CMC_STAT_PKG_PREFIXES_ARR[@]}"; do
      shopt -s nullglob
      for artifact in "${src}/${prefix}"-*.conda; do
        name=$(basename "${artifact}")
        echo "  ${subdir}: ${name}"
        rsync -a --checksum "${artifact}" "${dest}/"
        published_files+=("${dest}/${name}")
        copied=$((copied + 1))
      done
      shopt -u nullglob
    done

    if [[ "${copied}" -eq 0 ]]; then
      echo "  ${subdir}: no boreal-stat .conda files to copy (skip)"
      continue
    fi

    set_shared_file "${published_files[@]}"
    set_shared_dir "${dest}"
  done

  echo "Reindexing prod channel (conda index on channel root)..."
  bash "${ROOT}/scripts/conda/reindex_channel.sh" "${PUBLISH_DIR}"

  repodata_files=()
  for sub in linux-64 noarch; do
    dest="${PUBLISH_DIR}/${sub}"
    [[ -d "${dest}" ]] || continue
    for meta in repodata.json repodata_from_packages.json current_repodata.json index.html; do
      [[ -f "${dest}/${meta}" ]] && repodata_files+=("${dest}/${meta}")
    done
  done
  if [[ ${#repodata_files[@]} -gt 0 ]]; then
    set_shared_file "${repodata_files[@]}"
  fi

  echo "Published to ${PUBLISH_DIR} (dirs 2775 g+rwxs o+rx, files 664 g+rw o+r, group ${PUBLISH_GROUP})"
else
  echo "Skipping prod channel rsync (merge_request_event); fortiers upload may still run."
fi

# shellcheck source=load_ci_secrets.sh
source "${ROOT}/scripts/conda/load_ci_secrets.sh"
if ! bash "${ROOT}/scripts/conda/upload_fortiers.sh"; then
  echo "WARN: fortiers upload failed; prod channel publish completed above." >&2
  if [[ "${CMC_STAT_UPLOAD_FORTIERS_REQUIRED:-0}" == "1" ]]; then
    exit 1
  fi
fi
