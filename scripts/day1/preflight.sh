#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../lib/common.sh"
uf_init "${BASH_SOURCE[0]}"
exec python3 "$PROJECT_ROOT/src/ultrafast_wan/environment.py" preflight "$@"
