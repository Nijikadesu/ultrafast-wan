#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
source "$script_dir/lib/common.sh"
uf_init "$0"
exec python3 "$PROJECT_ROOT/src/ultrafast_wan/training.py" "$@"
