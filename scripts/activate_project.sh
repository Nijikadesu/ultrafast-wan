#!/usr/bin/env bash
# Source this in Bash; it configures only the current shell and child processes.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    printf 'Source this file: source scripts/activate_project.sh\n' >&2
    exit 2
fi
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)/lib/common.sh"
uf_init "${BASH_SOURCE[0]}"
