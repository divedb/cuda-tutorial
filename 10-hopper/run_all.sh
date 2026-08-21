#!/usr/bin/env bash
set -euo pipefail

root_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

targets=(
  10-hopper/01-thread-block-clusters/cluster_sync
  10-hopper/02-distributed-shared-memory/dsm_histogram
  10-hopper/03-tma-copy/tma_copy
  10-hopper/04-wgmma/wgmma
  10-hopper/05-dpx/dpx
  10-hopper/06-fp8/fp8
  10-hopper/07-ping-pong/ping_pong
  10-hopper/08-mbarrier/mbarrier
  10-hopper/09-syncthreads-lowering/syncthreads_lowering
)

cd "$root_dir"
make "${targets[@]}"
for target in "${targets[@]}"; do
  echo "===== $target ====="
  "bin/$target"
done
