#!/usr/bin/env bash
# Refuse prod publish when the built version is a hatch-vcs / .dev build.
# Prefer the conda artifact version (what we upload) over a dirty-tree hatch version.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"

version=""

# Built package: boreal-stat-<version>-*.conda / .tar.bz2
shopt -s nullglob
for pkg in build/channel/linux-64/boreal-stat-*.conda build/channel/linux-64/boreal-stat-*.tar.bz2; do
  base="$(basename "${pkg}")"
  # boreal-stat-2026.10.0-py312h....conda
  version="${base#boreal-stat-}"
  version="${version%%-py*}"
  break
done
shopt -u nullglob

if [[ -z "${version}" ]] && command -v pixi >/dev/null 2>&1 && [[ -f pyproject.toml ]]; then
  version="$(pixi run -e packaging hatch version 2>/dev/null | tail -n1 | tr -d '[:space:]')"
fi
if [[ -z "${version}" ]]; then
  version="$(python3 -c "from importlib.metadata import version; print(version('boreal-stat'))" 2>/dev/null || true)"
fi
if [[ -z "${version}" ]]; then
  version="$(python3 -c "import boreal.stat; print(boreal.stat.__version__)" 2>/dev/null || true)"
fi
if [[ -z "${version}" ]]; then
  echo "assert_release_version: could not determine package version" >&2
  exit 1
fi

if [[ "${version}" == *".dev"* ]]; then
  echo "assert_release_version: refusing publish for dev version '${version}'" >&2
  exit 1
fi

echo "assert_release_version: ok (${version})"
