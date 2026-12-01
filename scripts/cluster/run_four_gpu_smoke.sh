#!/usr/bin/env bash
# Cluster payload: one node, four full H100s, one Bash controller.
# The child tools launch their own torchrun. Do not wrap this in torchrun/mpirun.
set -eo pipefail
launcher_source="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/$(basename -- "${BASH_SOURCE[0]}")"

execute=0
checks_only=0
run_id="quad-smoke-$(date -u +%Y%m%dT%H%M%SZ)-$$"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --execute) execute=1; shift ;;
        --checks-only) checks_only=1; shift ;;
        --run-id)
            [[ $# -ge 2 ]] || { echo 'Missing --run-id value' >&2; exit 2; }
            run_id="$2"; shift 2 ;;
        -h|--help)
            echo 'Usage: bash scripts/cluster/run_four_gpu_smoke.sh [--run-id ID] [--checks-only] [--execute]'
            echo 'Default: print plan. Execute: NCCL, environment, 20->40 smoke, export, single-GPU inference.'
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
if [[ ! "$run_id" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    echo 'Use letters, numbers, dot, underscore or hyphen in --run-id.' >&2
    exit 2
fi

cluster_project="$(cd -- "$(dirname -- "$launcher_source")/../.." && pwd -P)"
cluster_workspace="${WORKSPACE_ROOT:-$(dirname "$cluster_project")}"
cluster_run="$cluster_project/runs/cluster/$run_id"
if [[ "$execute" == 0 ]]; then
    printf 'Plan only; no environment activation, directories, GPU queries or training.\n'
    printf 'Project: %s\nRun: %s\n' "$cluster_project" "$cluster_run"
    printf '1. Activate workspace and existing runtime; preserve scheduler CUDA_VISIBLE_DEVICES.\n'
    printf '2. Four-H100 NCCL check -> %s/nccl/report.json\n' "$cluster_run"
    printf '3. Four-GPU FA3 environment check -> %s/preflight/report.json\n' "$cluster_run"
    if [[ "$checks_only" == 0 ]]; then
        printf '4. Eight-prompt DMD2 smoke: 20 outer iterations, resume to total 40.\n'
        printf '5. Strict student export; standalone single-GPU four-step video.\n'
    fi
    printf 'Formal 4000-iteration training is a separate, gated entry.\n'
    exit 0
fi

# Source/Conda activation precedes nounset, since activation scripts may inspect
# unset interactive-shell variables. No HOME or system configuration changes.
source "$cluster_workspace/activate.sh" --keep-proxy
cd "$cluster_project"
source scripts/activate_project.sh
if [[ "${CONDA_PREFIX:-}" != "$UF_ENV_PREFIX" ]]; then
    source scripts/activate_runtime.sh
fi
set -u

if [[ "${WORLD_SIZE:-1}" != 1 || "${SLURM_NTASKS:-1}" != 1 ]]; then
    echo 'Submit one controller process on one node with four GPUs; do not start four copies of this script.' >&2
    exit 2
fi

# Reject symlink escapes and existing evidence before any mkdir/log write.
"$UF_PYTHON" - "$PROJECT_ROOT" "$cluster_run" "$run_id" <<'PATHS'
from pathlib import Path
import sys
root, run, identifier = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), sys.argv[3]
targets = [run, root / 'artifacts/models' / (identifier + '-student')]
for path in targets:
    resolved = path.resolve()
    if root not in resolved.parents or path.exists() or path.is_symlink():
        raise SystemExit('Refusing unsafe/existing output: ' + str(path))
    for ancestor in (path, *path.parents):
        if ancestor == root:
            break
        if ancestor.is_symlink():
            raise SystemExit('Output ancestor is a symlink: ' + str(ancestor))
PATHS

mkdir -p "$cluster_project/runs/cluster"
mkdir "$cluster_run"
mkdir "$cluster_run/logs" "$cluster_run/preflight"
exec > >(tee -a "$cluster_run/cluster.log") 2>&1

# Set run-specific paths AFTER activation. Direct Python controllers avoid
# re-reading local.env in nested wrappers and replacing these unique paths.
export UF_RUN_DIR="$cluster_run/train-smoke"
export UF_EXPORT_DIR="$PROJECT_ROOT/artifacts/models/$run_id-student"
export UF_TEXT_DATA="$PROJECT_ROOT/artifacts/data/text_smoke"
"$UF_PYTHON" - "$cluster_run" "$launcher_source" "$checks_only" <<'MANIFEST'
from datetime import datetime, timezone
import hashlib, json, os, socket, subprocess, sys
from pathlib import Path
run, launcher, checks = Path(sys.argv[1]), Path(sys.argv[2]), bool(int(sys.argv[3]))
root = Path(os.environ['PROJECT_ROOT'])
manifest = {'started_utc': datetime.now(timezone.utc).isoformat(), 'hostname': socket.gethostname(),
            'project_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
            'project_dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=root, text=True).strip()),
            'launcher': str(launcher), 'launcher_sha256': hashlib.sha256(launcher.read_bytes()).hexdigest(),
            'runtime_python': os.environ['UF_PYTHON'], 'checks_only': checks,
            'scheduler_cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
            'smoke_data': os.environ['UF_TEXT_DATA'], 'smoke_run': os.environ['UF_RUN_DIR'],
            'student_export': os.environ['UF_EXPORT_DIR'], 'formal_training_started': False}
(run / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
MANIFEST
current_stage='initialization'
finish() {
    result=$?
    trap - EXIT
    "$UF_PYTHON" - "$cluster_run" "$current_stage" "$result" "$checks_only" <<'STATUS' || true
from datetime import datetime, timezone
import json, os
from pathlib import Path
import sys
run, stage, code = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
checks = bool(int(sys.argv[4]))
state = {'status': ('checks_completed' if checks else 'commands_completed') if code == 0 else 'failed',
         'last_stage': stage, 'exit_code': code, 'finished_utc': datetime.now(timezone.utc).isoformat(),
         'smoke_run': os.environ['UF_RUN_DIR'], 'student_export': os.environ['UF_EXPORT_DIR'],
         'formal_training_started': False, 'video_quality_review': 'not_run' if checks else 'pending'}
(run / 'status.json').write_text(json.dumps(state, indent=2) + '\n')
STATUS
    printf '\nJob exit=%s; evidence: %s\n' "$result" "$cluster_run"
    exit "$result"
}
trap finish EXIT

stage() {
    current_stage="$1"; shift
    printf '\n[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$current_stage"
    "$@" 2>&1 | tee "$cluster_run/logs/$current_stage.log"
}

# NCCL inventory refuses an incorrect allocation before Torch/GPU execution.
stage nccl "$UF_PYTHON" "$PROJECT_ROOT/tools/check_nccl.py" \
    --run-dir "$cluster_run/nccl" --execute

current_stage='preflight'
printf '\n[preflight] Four-GPU FA3 environment check\n'
"$UF_PYTHON" "$PROJECT_ROOT/src/ultrafast_wan/environment.py" preflight \
    --attention fa3 --expected-gpus 4 --execute \
    > "$cluster_run/preflight/report.json" 2> "$cluster_run/preflight/stderr.log"
"$UF_PYTHON" - "$cluster_run/preflight/report.json" <<'PREFLIGHT'
import json, sys
report = json.load(open(sys.argv[1]))
probe = report.get('probe', {})
if not (report.get('mode') == 'executed' and report.get('passed') is True
        and report.get('errors') == [] and probe.get('cuda_available') is True
        and len(probe.get('gpus', [])) == 4 and probe.get('attention_backend') == 'fa3'):
    raise SystemExit('Four-GPU environment gate failed; inspect report/stderr.')
print('Four-GPU environment gate passed.')
PREFLIGHT
if [[ "$checks_only" == 1 ]]; then
    current_stage='checks_completed'
    exit 0
fi

stage train20 "$UF_PYTHON" "$PROJECT_ROOT/src/ultrafast_wan/day1.py" smoke --steps 20 --execute
stage resume40 "$UF_PYTHON" "$PROJECT_ROOT/src/ultrafast_wan/day1.py" smoke \
    --resume-from "$UF_RUN_DIR/checkpoint-20" --steps 40 --execute
stage export "$UF_PYTHON" "$PROJECT_ROOT/src/ultrafast_wan/day1.py" export \
    --checkpoint "$UF_RUN_DIR/checkpoint-40" --execute

# Inference is a standalone process on the first allocated GPU, not four ranks.
inference_gpu="$("$UF_PYTHON" - "$cluster_run/nccl/report.json" <<'GPU'
import json, sys
print(json.load(open(sys.argv[1]))['observed_devices'][0]['uuid'])
GPU
)"
stage infer env CUDA_VISIBLE_DEVICES="$inference_gpu" "$UF_PYTHON" \
    "$PROJECT_ROOT/src/ultrafast_wan/day1.py" infer --output "$cluster_run/inference" --execute
current_stage='smoke_commands_completed_pending_review'
printf '\n20->40 smoke/export/inference commands completed. Inspect video and training logs before acceptance.\n'
