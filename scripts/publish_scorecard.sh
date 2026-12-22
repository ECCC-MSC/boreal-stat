#!/usr/bin/env bash
# Publish boreal-stat scorecard HTML to ~/public_html.
#
# Same pattern as boreal-postproc scripts/publish_real_bench.sh:
#   1. refresh HTML + docs from Mojo_vs_rdiag.md
#   2. wipe public_html/boreal-stat-scorecard
#   3. rsync/cp world-readable
#
# Usage:
#
#   bash scripts/publish_scorecard.sh
#   pixi run publish-scorecard
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-$ROOT/out/scorecard}"
if [[ -n "${PUBLIC_HTML_OVERRIDE:-}" ]]; then
  PUBLIC_HTML="$PUBLIC_HTML_OVERRIDE"
elif [[ -d "$HOME/public_html" ]]; then
  PUBLIC_HTML="$(readlink -f "$HOME/public_html" 2>/dev/null || echo "$HOME/public_html")"
else
  PUBLIC_HTML="$HOME/public_html"
fi
DEST="${DEST:-$PUBLIC_HTML/boreal-stat-scorecard}"

cd "$ROOT"

if ! command -v pixi >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  if [[ -n "${PIXI_SSM:-}" ]]; then . r.load.dot "${PIXI_SSM}"; fi
fi

echo "==> refresh scorecard HTML + docs"
pixi run scorecard

if [[ ! -f "$OUT_DIR/index.html" ]]; then
  echo "error: missing $OUT_DIR/index.html" >&2
  exit 1
fi
if [[ ! -f "$OUT_DIR/speedups.html" ]]; then
  echo "error: missing $OUT_DIR/speedups.html" >&2
  exit 1
fi

echo "==> wipe published scorecard: $DEST"
rm -rf "$DEST"
mkdir -p "$DEST"

echo "==> publish $OUT_DIR -> $DEST"
if command -v rsync >/dev/null 2>&1; then
  rsync -a "$OUT_DIR"/ "$DEST"/
else
  cp -a "$OUT_DIR"/. "$DEST"/
fi
chmod -R a+rX "$DEST"

echo "==> done"
echo "    local:  $OUT_DIR/index.html"
echo "    public: $DEST/index.html"
echo "    speeds: $DEST/speedups.html"
echo "    url:    the project documentation site
echo "    speeds: the project documentation site
