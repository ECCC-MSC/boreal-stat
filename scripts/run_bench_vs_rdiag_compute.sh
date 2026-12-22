#!/usr/bin/env bash
# boreal-stat scoreboard bench: Mojo vs classic r.diag on a compute cluster (128 CPUs).
# Updates inspiration/r.diag/docs/Mojo_vs_rdiag.md (scorecard source ledger).
set -eo pipefail

export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
unset PYTHONPATH

# Compute nodes need the science proxy for conda/max-nightly.
export http_proxy="${http_proxy:-}"
export https_proxy="${https_proxy:-}"
export HTTP_PROXY="${HTTP_PROXY:-$http_proxy}"
export HTTPS_PROXY="${HTTPS_PROXY:-$https_proxy}"

ROOT=""
IRDIAG="${ROOT}/inspiration/r.diag"
LIVE="${IRDIAG}/docs/bench_pbs_live.log"
LOG="${IRDIAG}/docs/bench_pbs.log"
: > "$LIVE"
log() { echo "$@" | tee -a "$LIVE"; }

cd "$IRDIAG"
exec > >(tee -a "$LOG" "$LIVE") 2>&1

log "=== START host=$(hostname) date=$(date -Is) pwd=$(pwd) ==="

set +u
if [[ -e "${PIXI_SSM:-}" ]]; then
  if [[ -n "${PIXI_SSM:-}" ]]; then . r.load.dot "${PIXI_SSM}"; fi
elif [[ -e "${PIXI_SSM:-}" ]]; then
  if [[ -n "${PIXI_SSM:-}" ]]; then . r.load.dot "${PIXI_SSM}"; fi
fi
if ! command -v pixi >/dev/null 2>&1; then
  for cand in \
    "${PIXI_SSM:-}/bin" \
    "${PIXI_SSM:-}/bin" \
    "${PIXI_SSM:-}/bin"
  do
    if [[ -x "${cand}/pixi" ]]; then
      export PATH="${cand}:${PATH}"
      break
    fi
  done
fi
. r.load.dot rpn/diag/20260513/r.diag_6.5.13-inteloneapi-2025.1.0_rhel-9-graniterapids-64
set -u

log "pixi=$(command -v pixi || echo MISSING)"
log "r.diag=$(command -v r.diag || echo MISSING)"
command -v pixi >/dev/null 2>&1 || { log "FATAL: pixi not found"; exit 127; }
command -v r.diag >/dev/null 2>&1 || { log "FATAL: r.diag not found"; exit 127; }

if [[ ! -x .pixi/envs/default/bin/python ]]; then
  log "=== pixi install (no prebuilt env) ==="
  pixi install
else
  log "=== reuse existing .pixi/envs/default ==="
fi

log "=== build-mojo ==="
pixi run build-mojo

log "=== fixture-bench ==="
pixi run fixture-bench

log "=== bench-vs-rdiag --detail --repeats 3 ==="
pixi run bench-vs-rdiag -- --detail --repeats 3
ec=$?

log "=== DONE ec=$ec date=$(date -Is) host=$(hostname) ==="
# Copy ledger host line sanity
head -20 docs/Mojo_vs_rdiag.md | tee -a "$LIVE" || true
exit "$ec"
