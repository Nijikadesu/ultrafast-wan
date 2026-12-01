#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/lib/common.sh"
uf_init "${BASH_SOURCE[0]}"
exec python3 "$PROJECT_ROOT/tools/preprocess_formal_text.py" "$@"
