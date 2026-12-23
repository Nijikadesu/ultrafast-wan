#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
source "$script_dir/lib/common.sh"
uf_init "$0"
# Match the original training launcher activation only when executing.
for argument in "$@"; do
    if [[ "$argument" == --execute ]]; then
        source "$PROJECT_ROOT/scripts/activate_runtime.sh"
        break
    fi
done
exec python3 "$PROJECT_ROOT/src/ultrafast_wan/step_ablation.py" "$@"
