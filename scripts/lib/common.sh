#!/usr/bin/env bash
# Shared shell initialization. Controllers parse their own flags; no action is
# executed here. Keep this file compatible with Bash 3.2 for local dry-runs.

uf_init() {
    # Resolve the library itself so both sourced project activation and the
    # nested Day 1 wrappers use the same root.
    PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
    local workspace_activation="${UF_WORKSPACE_ACTIVATION:-${WORKSPACE_ROOT:-$(dirname "$PROJECT_ROOT")}/activate.sh}"
    if [[ -f "$workspace_activation" ]]; then
        # Internal wrappers preserve an intentionally disabled proxy.
        source "$workspace_activation" --keep-proxy >&2
    fi
    if [[ -f "$PROJECT_ROOT/configs/local.env" ]]; then
        source "$PROJECT_ROOT/configs/local.env"
    fi
    if [[ -f "$PROJECT_ROOT/configs/local-git/git/config" ]]; then
        # Old Git ignores GIT_CONFIG_GLOBAL/COUNT. Only the git child gets an
        # XDG overlay including the original workspace config unchanged.
        UF_GIT_REAL="${UF_GIT_REAL:-$(type -P git)}"
        export UF_GIT_REAL
        case ":$PATH:" in
            *":$PROJECT_ROOT/scripts/git-bin:"*) ;;
            *) export PATH="$PROJECT_ROOT/scripts/git-bin:$PATH" ;;
        esac
    fi
    UF_ENV_NAME="${UF_ENV_NAME:-ultrafast-wan}"
    if [[ -n "${TOOLS_ROOT:-}" ]]; then
        UF_ENV_PREFIX="${UF_ENV_PREFIX:-$TOOLS_ROOT/conda-envs/$UF_ENV_NAME}"
        UF_BUILD_PREFIX="${UF_BUILD_PREFIX:-$TOOLS_ROOT/conda-envs/ultrafast-wan-build}"
    else
        # A portable placeholder for dry-runs; installation requires an explicit
        # managed workspace or an explicitly approved project-local prefix.
        UF_ENV_PREFIX="${UF_ENV_PREFIX:-$PROJECT_ROOT/.runtime/envs/$UF_ENV_NAME}"
        UF_BUILD_PREFIX="${UF_BUILD_PREFIX:-$PROJECT_ROOT/.runtime/build}"
    fi
    export UF_BUILD_PREFIX
    # Triton can compile a host launcher during import/JIT. Supply only the
    # managed compilers that exist; preserve even explicitly empty overrides.
    if [[ -z "${CC+x}" && -f "$UF_BUILD_PREFIX/bin/x86_64-conda-linux-gnu-gcc" && -x "$UF_BUILD_PREFIX/bin/x86_64-conda-linux-gnu-gcc" ]]; then
        export CC="$UF_BUILD_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
    fi
    if [[ -z "${CXX+x}" && -f "$UF_BUILD_PREFIX/bin/x86_64-conda-linux-gnu-g++" && -x "$UF_BUILD_PREFIX/bin/x86_64-conda-linux-gnu-g++" ]]; then
        export CXX="$UF_BUILD_PREFIX/bin/x86_64-conda-linux-gnu-g++"
    fi
    UF_PYTHON="${UF_PYTHON:-$UF_ENV_PREFIX/bin/python}"
    UF_FASTVIDEO_DIR="${UF_FASTVIDEO_DIR:-$PROJECT_ROOT/third_party/FastVideo}"
    UF_RBA_DIR="${UF_RBA_DIR:-$PROJECT_ROOT/third_party/ResearchBoost-Agent}"
    UF_MODEL_PATH="${UF_MODEL_PATH:-$PROJECT_ROOT/artifacts/models/Wan2.1-T2V-1.3B-Diffusers}"
    UF_TEXT_DATA="${UF_TEXT_DATA:-$PROJECT_ROOT/artifacts/data/text_smoke}"
    UF_RUN_DIR="${UF_RUN_DIR:-$PROJECT_ROOT/runs/day1-smoke}"
    UF_EXPORT_DIR="${UF_EXPORT_DIR:-$PROJECT_ROOT/artifacts/models/day1-student}"
    export PROJECT_ROOT UF_ENV_NAME UF_ENV_PREFIX UF_PYTHON UF_FASTVIDEO_DIR
    export UF_RBA_DIR UF_MODEL_PATH UF_TEXT_DATA UF_RUN_DIR UF_EXPORT_DIR
    # Project-specific JIT defaults stay in the shared workspace. Preserve
    # existing explicit settings; never redirect the real HOME or native pip.
    if [[ -n "${WORKSPACE_ENV:-}" ]]; then
        export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$WORKSPACE_ENV/cache}"
        export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$WORKSPACE_ENV/cache/torchinductor}"
        export MPLCONFIGDIR="${MPLCONFIGDIR:-$WORKSPACE_ENV/cache/matplotlib}"
        export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$WORKSPACE_ENV/cache/torch_extensions}"
        export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$WORKSPACE_ENV/cache/triton}"
        export FLASH_ATTENTION_HOME="${FLASH_ATTENTION_HOME:-$WORKSPACE_ENV/cache/flash-attention}"
        export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$WORKSPACE_ENV}"
        export CUTE_DSL_CACHE_DIR="${CUTE_DSL_CACHE_DIR:-$WORKSPACE_ENV/cache/cute-dsl}"
        export TVM_FFI_CACHE_DIR="${TVM_FFI_CACHE_DIR:-$WORKSPACE_ENV/cache/tvm-ffi}"
    fi
    export PYTHONDONTWRITEBYTECODE=1
    # AFS can report the workspace owner's UID even when SSH enters as root.
    # Trust only this user-authorized project and its named source slots in
    # this process environment. Never write safe.directory=* or global config.
    uf_trust_git_path "$PROJECT_ROOT"
    local repo
    while IFS= read -r repo; do
        [[ "$repo" =~ ^[A-Za-z0-9_.-]+$ ]] || return 2
        uf_trust_git_path "$PROJECT_ROOT/third_party/$repo"
    done < <(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("\n".join(r["name"] for r in d["repositories"]))' "$PROJECT_ROOT/configs/upstreams.lock.json")
}

uf_trust_git_path() {
    local path="$1" count="${GIT_CONFIG_COUNT:-0}" index key_name value_name
    [[ "$count" =~ ^[0-9]+$ ]] || { printf 'Invalid GIT_CONFIG_COUNT\n' >&2; return 2; }
    index=0
    while [[ "$index" -lt "$count" ]]; do
        key_name="GIT_CONFIG_KEY_$index"
        value_name="GIT_CONFIG_VALUE_$index"
        if [[ "${!key_name:-}" == safe.directory && "${!value_name:-}" == "$path" ]]; then return 0; fi
        index=$((index + 1))
    done
    export "GIT_CONFIG_KEY_$count=safe.directory"
    export "GIT_CONFIG_VALUE_$count=$path"
    export GIT_CONFIG_COUNT=$((count + 1))
}

uf_run() {
    printf '[plan]'
    printf ' %q' "$@"
    printf '\n'
    if [[ "${UF_EXECUTE:-0}" == 1 ]]; then
        "$@"
    fi
}
