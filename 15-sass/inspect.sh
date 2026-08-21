#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source_file="$repo_dir/15-sass/uniform_register_predicate.cu"
temporary_dir=$(mktemp -d)
trap 'rm -rf -- "$temporary_dir"' EXIT

nvcc -O3 -std=c++17 -arch=sm_90a -I"$repo_dir/common" --cubin \
    "$source_file" -o "$temporary_dir/uniform.cubin"
nvdisasm "$temporary_dir/uniform.cubin" > "$temporary_dir/uniform.sass"

echo "Uniform-register SASS (UR operands and U-prefixed instructions):"
rg '(^|[^[:alnum:]_])(UR[0-9]+|S2UR|ULDC|UMOV|UIADD3|ULEA)([^[:alnum:]_]|$)' \
    "$temporary_dir/uniform.sass"

echo
echo "Uniform-predicate SASS (UP operands):"
rg '(^|[^[:alnum:]_])!?UP([0-9]+|T)([^[:alnum:]_]|$)' \
    "$temporary_dir/uniform.sass"
