#!/usr/bin/env bash
# Compatibility wrapper — prefer scripts/build_mojo_extensions.sh
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/build_mojo_extensions.sh"
