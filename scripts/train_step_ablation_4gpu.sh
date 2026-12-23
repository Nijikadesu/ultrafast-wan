#!/usr/bin/env bash
# Four H100s, independent 2-step then 10-step distillation. Dry-run by default.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
exec bash "$script_dir/train_step_ablation.sh"     --run-root runs/step-ablation-4gpu-v2 --order 2 10 "$@" --num-gpus 4
