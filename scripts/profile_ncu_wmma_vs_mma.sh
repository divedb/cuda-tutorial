#!/bin/bash
# ============================================================================
# NCU profiling script for the WMMA vs MMA GEMM comparison.
# ----------------------------------------------------------------------------
# Produces two artifacts under build/:
#   ncu_wmma_vs_mma.ncu-rep        - full Nsight Compute report (open with
#                                    ncu-ui) for interactive analysis.
#   ncu_wmma_vs_mma_metrics.csv    - CSV of the most informative metrics for
#                                    Tensor Core utilization, memory hierarchy
#                                    pressure, instruction mix, and occupancy.
#
# Usage:
#   ./scripts/profile_ncu_wmma_vs_mma.sh
#
# Optional env knobs:
#   TARGET   - override the binary to profile (default: bin/06-tensorcore/compare_wmma_mma)
#   OUT_PREFIX - override the report path prefix
# ============================================================================
set -euo pipefail

# Run from repo root regardless of where the script is invoked from.
cd "$(dirname "$0")/.."

TARGET="${TARGET:-bin/06-tensorcore/compare_wmma_mma}"
OUT_PREFIX="${OUT_PREFIX:-build/ncu_wmma_vs_mma}"

if ! command -v ncu >/dev/null 2>&1; then
    echo "ERROR: 'ncu' (Nsight Compute) not found on PATH." >&2
    exit 1
fi

mkdir -p build

# Build with lineinfo so the NCU source view works.
# We invoke the per-target build rule directly with profile flags rather than
# `make profile` (which would trigger `all` and rebuild every sample). The
# Makefile exposes NVCC_FLAGS as an override-able variable, so we just prepend
# the profile flags. We also delete the existing binary first to force a
# recompile.
echo "[build] recompiling $TARGET with -lineinfo"
rm -f "$TARGET"
make "NVCC_FLAGS=-O3 -arch=sm_80 -std=c++17 -lineinfo" \
     06-tensorcore/compare_wmma_mma
if [ ! -x "$TARGET" ]; then
    echo "ERROR: $TARGET not built." >&2
    exit 1
fi

# ----------------------------------------------------------------------------
# Metric selection rationale (see 06-tensorcore/NCU_ANALYSIS.md for details):
#
#   sm__pipe_tensor_op_hmma_cycles_active  - Tensor Core (HMMA) pipe active
#   sm__throughput                         - overall SM issue throughput
#   dram__throughput                       - HBM/GDDR pressure
#   l1tex__throughput                      - L1 / shared-memory pressure
#   lts__throughput                        - L2 pressure
#   sm__warps_active                       - achieved occupancy
#   smsp__inst_executed_pipe_tensor_op_hmma - # HMMA warp instructions issued
#   smsp__inst_executed_pipe_lsu           - # load/store warp instructions
#   sm__inst_executed_op_ldsm              - # ldmatrix instructions
#   smsp__average_warp_latency_issue_stalled_long_scoreboard
#                                          - cycles waiting on global / shmem
#                                            loads (the WMMA-vs-MMA differentiator)
# ----------------------------------------------------------------------------
METRICS=$(cat <<'EOF'
sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed,
sm__throughput.avg.pct_of_peak_sustained_elapsed,
dram__throughput.avg.pct_of_peak_sustained_elapsed,
l1tex__throughput.avg.pct_of_peak_sustained_elapsed,
lts__throughput.avg.pct_of_peak_sustained_elapsed,
sm__warps_active.avg.pct_of_peak_sustained_active,
smsp__inst_executed_pipe_tensor_op_hmma.sum,
smsp__inst_executed_pipe_lsu.sum,
sm__inst_executed_op_ldsm.sum,
smsp__average_warp_latency_issue_stalled_long_scoreboard.ratio,
smsp__average_warp_latency_issue_stalled_short_scoreboard.ratio,
smsp__average_warps_active_per_issue_active.ratio
EOF
)
# Strip newlines so ncu sees one comma-separated list.
METRICS=$(echo "$METRICS" | tr -d '\n')

# The comparison binary launches each kernel twice (warmup + timed).
# Capture all 4 launches; NCU groups them by mangled kernel name in the report
# and the CSV includes a "Kernel Name" column so the two variants are easy to
# separate downstream.
LAUNCH_COUNT=4

echo ""
echo "[1/2] Full NCU report -> ${OUT_PREFIX}.ncu-rep"
ncu --set full \
    --force \
    --kernel-name regex:"gemm" \
    --launch-count "$LAUNCH_COUNT" \
    --import-source yes \
    -o "$OUT_PREFIX" \
    "$TARGET"

echo ""
echo "[2/2] Per-kernel metric extract -> ${OUT_PREFIX}_metrics.csv"
# Filter to lines that start with a quote so we drop the target binary's own
# stdout that NCU interleaves into its CSV stream.
ncu --metrics "$METRICS" \
    --force \
    --kernel-name regex:"gemm" \
    --launch-count "$LAUNCH_COUNT" \
    --csv \
    "$TARGET" 2>/dev/null \
    | grep '^"' \
    | tee "${OUT_PREFIX}_metrics.csv" >/dev/null

echo ""
echo "Done. Open the report:"
echo "  ncu-ui ${OUT_PREFIX}.ncu-rep"
echo ""
echo "Quick comparison table from the CSV:"
echo "  column -t -s, ${OUT_PREFIX}_metrics.csv | less -S"
echo ""
echo "Next: fill in 06-tensorcore/NCU_ANALYSIS.md with the values from"
echo "      ${OUT_PREFIX}_metrics.csv (see the empty tables in that file)."
