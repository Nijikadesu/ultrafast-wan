#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../lib" && pwd -P)/common.sh"
uf_init "$0"
exec python3 "$PROJECT_ROOT/tools/prepare_model_assets.py" "$@"
