#!/usr/bin/env bash
# Source in the current shell (exports persist).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../site_env.sh
source "${ROOT}/scripts/site_env.sh" 2>/dev/null || true

_resolve_secrets_file() {
  if [[ -n "${CMC_CI_SECRETS_FILE:-}" ]]; then
    echo "${CMC_CI_SECRETS_FILE}"
    return 0
  fi
  if [[ -n "${CMC_STAT_SECRETS_FILE:-}" ]]; then
    echo "${CMC_STAT_SECRETS_FILE}"
    return 0
  fi
  echo "${HOME}/.config/profile-secrets/secrets.sh"
}

load_ci_secrets() {
  local secrets_file
  secrets_file="$(_resolve_secrets_file)"

  if [[ ! -f "${secrets_file}" ]]; then
    echo "No secrets file (optional); tried:"
    [[ -n "${CMC_CI_SECRETS_FILE:-}" ]] && echo "  CMC_CI_SECRETS_FILE=${CMC_CI_SECRETS_FILE}"
    [[ -n "${CMC_STAT_SECRETS_FILE:-}" ]] && echo "  CMC_STAT_SECRETS_FILE=${CMC_STAT_SECRETS_FILE}"
    echo "  ${HOME}/.config/profile-secrets/secrets.sh"
    echo "  Or set GitLab CI/CD variable ANACONDA_API_KEY (masked, protected)"
    return 0
  fi

  # shellcheck disable=SC1090
  set -a
  source "${secrets_file}"
  set +a
  echo "Loaded CI secrets from ${secrets_file} (runner: $(whoami), HOME=${HOME})"

  if [[ -z "${ANACONDA_API_KEY:-}" && -n "${CMC_STAT_ANACONDA_API_KEY:-}" ]]; then
    export ANACONDA_API_KEY="${CMC_STAT_ANACONDA_API_KEY}"
  fi

  if [[ -n "${ANACONDA_API_KEY:-}" ]]; then
    echo "Anaconda API key is set (fortiers upload enabled)"
  else
    echo "WARNING: ${secrets_file} did not define ANACONDA_API_KEY" >&2
  fi
  return 0
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "ERROR: source this script so exports persist, e.g.:" >&2
  echo "  source ${BASH_SOURCE[0]}" >&2
  exit 1
fi

load_ci_secrets
