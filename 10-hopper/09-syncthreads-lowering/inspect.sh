#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source_file="$repo_dir/10-hopper/09-syncthreads-lowering/syncthreads_lowering.cu"
temporary_dir=$(mktemp -d)
trap 'rm -rf -- "$temporary_dir"' EXIT

nvcc -O3 -std=c++17 -arch=sm_90a -I"$repo_dir/common" \
  --ptx "$source_file" -o "$temporary_dir/lowering.ptx"
nvcc -O3 -std=c++17 -arch=sm_90a -I"$repo_dir/common" \
  --cubin "$source_file" -o "$temporary_dir/lowering.cubin"

echo "PTX synchronization instructions:"
rg -n 'bar\.|mbarrier' "$temporary_dir/lowering.ptx" || true

echo
echo "SASS synchronization instructions:"
if command -v nvdisasm >/dev/null 2>&1; then
  nvdisasm "$temporary_dir/lowering.cubin" | rg 'BAR|MBAR' || true
else
  echo "nvdisasm is not installed; PTX result above is still available."
fi
