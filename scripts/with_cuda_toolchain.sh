#!/usr/bin/env bash
# Apply the workspace build toolchain only to one child command.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/lib" && pwd -P)/common.sh"
uf_init "$0"
if [[ "$#" -eq 0 || -z "${TOOLS_ROOT:-}" ]]; then
    printf 'Usage: scripts/with_cuda_toolchain.sh COMMAND [ARGS...] (activate workspace first)\n' >&2
    exit 2
fi
build_prefix="${UF_BUILD_PREFIX:-$TOOLS_ROOT/conda-envs/ultrafast-wan-build}"
for executable in nvcc x86_64-conda-linux-gnu-gcc x86_64-conda-linux-gnu-g++ cmake ninja; do
    [[ -x "$build_prefix/bin/$executable" ]] || { printf 'Missing build tool: %s\n' "$executable" >&2; exit 2; }
done
export CUDA_HOME="$build_prefix" CUDACXX="$build_prefix/bin/nvcc"
export CC="$build_prefix/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$build_prefix/bin/x86_64-conda-linux-gnu-g++" CUDAHOSTCXX="$build_prefix/bin/x86_64-conda-linux-gnu-g++"
export PATH="$build_prefix/bin:$PATH"
export CUDA_INC_PATH="$build_prefix/targets/x86_64-linux/include"
export CPATH="$build_prefix/targets/x86_64-linux/include${CPATH:+:$CPATH}"
export MAX_JOBS="${MAX_JOBS:-4}" NVCC_THREADS="${NVCC_THREADS:-1}"
export FLASH_ATTENTION_HOME="${FLASH_ATTENTION_HOME:-${WORKSPACE_ENV:-$WORKSPACE_ROOT/.workspace-env}/cache/flash-attention}"
exec "$@"
