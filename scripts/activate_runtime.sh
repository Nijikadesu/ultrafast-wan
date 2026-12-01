#!/usr/bin/env bash
# Source the existing system Conda manager and activate the workspace environment.
# This does not create an environment, initialize shell startup files or move Conda.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    printf 'Source this file: source scripts/activate_runtime.sh\n' >&2
    exit 2
fi
_uf_activation_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "$_uf_activation_dir/activate_project.sh" || return
UF_CONDA_EXE="${UF_CONDA_EXE:-/opt/conda/bin/conda}"
if [[ ! -x "$UF_CONDA_EXE" || ! -x "$UF_PYTHON" ]]; then
    printf 'The existing Conda manager and prepared project environment are required.\n' >&2
    return 2
fi
_uf_conda_base="$("$UF_CONDA_EXE" info --base)" || return
source "$_uf_conda_base/etc/profile.d/conda.sh" || return
conda activate "$UF_ENV_PREFIX" || return
# Keep fixed workspace launchers ahead of project commands, as required by the
# workspace rules; the Conda environment's Python remains on PATH.
source "$_uf_activation_dir/activate_project.sh" || return
if [[ "${CONDA_PREFIX:-}" != "$UF_ENV_PREFIX" ]]; then
    printf 'Activated Conda prefix does not match the managed project environment.\n' >&2
    return 2
fi
export UF_CONDA_EXE
unset _uf_activation_dir _uf_conda_base
