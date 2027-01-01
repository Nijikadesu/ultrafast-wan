#!/usr/bin/env bash
# Run the ten-step student independently on four GPUs.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
exec bash "$script_dir/train_step_ablation.sh" --run-root runs/step-ablation-4gpu-v2 --order 10 "$@" --num-gpus 4
