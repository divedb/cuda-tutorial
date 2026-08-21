#!/bin/bash
# ============================================================================
# NCU comparison of cute_dispatch::SinglePrefillWithKVCacheDispatched vs
# flashinfer::SinglePrefillWithKVCacheDispatched across a sweep of parameter
# configurations.
#
# For every (configuration, backend) pair this script:
#   - re-launches the matching example binary under ncu with a focused set of
#     attention-relevant metrics,
#   - records the raw NCU CSV per run,
#   - aggregates every run into build/ncu_compare/summary.csv, and
#   - prints a side-by-side comparison table to stdout.
#
# It also writes one full .ncu-rep for the baseline (S=1024, Hq=32, Hkv=8,
# causal) per backend so the source view and full rule set can be inspected
# interactively with `ncu-ui`.
#
# Usage:
#   ./scripts/profile_ncu_cute_vs_flashinfer.sh
#
# Optional env:
#   CONFIGS   - override the config list (space-separated 4-tuples, see below)
#   OUT_DIR   - override the output directory (default: build/ncu_compare)
# ============================================================================
set -euo pipefail

# Run from repo root regardless of where the script is invoked from.
cd "$(dirname "$0")/.."

if ! command -v ncu >/dev/null 2>&1; then
    echo "ERROR: 'ncu' (Nsight Compute) not found on PATH." >&2
    exit 1
fi

FLASHINFER_BIN=bin/13-attention/gqa_flashinfer
CUTE_BIN=bin/13-attention/gqa_cute_dispatched
OUT_DIR="${OUT_DIR:-build/ncu_compare}"
mkdir -p "$OUT_DIR"

# ----------------------------------------------------------------------------
# Rebuild both binaries with -lineinfo so the NCU source view works. The two
# example files share a Makefile rule pattern; we use NVCC_FLAGS as an override
# to inject -lineinfo while keeping each target's own -arch and includes.
# ----------------------------------------------------------------------------
rebuild_with_lineinfo() {
    local target="$1"; shift
    echo "[build] recompiling $target with -lineinfo"
    rm -f "$target"
    # The per-target rules in the Makefile set NVCC_FLAGS for arch/std; we
    # only override by appending -lineinfo via the LDLIBS-free path. Use a
    # sub-make so the target-specific NVCC_FLAGS still apply.
    if [ "$target" = "$FLASHINFER_BIN" ]; then
        make 13-attention/gqa_flashinfer NVCC_FLAGS="-O3 -arch=sm_89 -std=c++17 -lineinfo" >/dev/null
    else
        make 13-attention/gqa_cute_dispatched NVCC_FLAGS="-O3 -arch=sm_89 -std=c++17 -lineinfo" >/dev/null
    fi
}
rebuild_with_lineinfo "$FLASHINFER_BIN"
rebuild_with_lineinfo "$CUTE_BIN"

# ----------------------------------------------------------------------------
# Configurations to sweep. Each row is "<S> <Hq> <Hkv> <causal:0|1>" and the
# example binaries accept exactly these positional arguments (the FlashInfer
# binary takes only the first three and is always causal; for fairness the
# non-causal row is only run against the CuTe binary's flag, see below).
#
# Coverage:
#   - short / medium / long / very-long sequence GQA (group size 4)
#   - MQA (group size 32)
#   - MHA (group size 1)
#   - non-causal GQA
# ----------------------------------------------------------------------------
CONFIGS_DEFAULT=(
    "512 32 8 1"
    "1024 32 8 1"
    "2048 32 8 1"
    "4096 32 8 1"
    "2048 32 1 1"
    "2048 8 8 1"
)
# shellcheck disable=SC2206
CONFIGS=(${CONFIGS:-"${CONFIGS_DEFAULT[@]}"})

# ----------------------------------------------------------------------------
# Metric selection. Rationale:
#
#   gpu__time_duration                      - end-to-end kernel duration
#   sm__warps_active                        - achieved occupancy
#   sm__throughput                          - overall SM pipe issue pressure
#   dram__throughput                        - HBM/GDDR pressure (attention is
#                                             memory-bound in the long-seq
#                                             regime)
#   dram__bytes                             - total external bytes moved
#   sm__pipe_tensor_op_hmma_cycles_active   - HMMA (FP16 tensor core) pipe util
#   smsp__inst_executed_pipe_tensor_op_hmma - # HMMA warp instructions issued
#   smsp__inst_executed_pipe_lsu            - # load/store warp instructions
#   sm__inst_executed_op_ldsm               - # ldmatrix instructions
#   lts__t_sector_hit_rate                  - L2 cache hit rate
#   l1tex__t_sector_hit_rate                - L1 cache hit rate
# ----------------------------------------------------------------------------
METRICS=$(cat <<'EOF'
gpu__time_duration.sum,
sm__warps_active.avg.pct_of_peak_sustained_active,
sm__throughput.avg.pct_of_peak_sustained_elapsed,
dram__throughput.avg.pct_of_peak_sustained_elapsed,
dram__bytes.sum,
sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed,
smsp__inst_executed_pipe_tensor_op_hmma.sum,
smsp__inst_executed_pipe_lsu.sum,
sm__inst_executed_op_ldsm.sum,
lts__t_sector_hit_rate.pct,
l1tex__t_sector_hit_rate.pct
EOF
)
METRICS=$(echo "$METRICS" | tr -d '\n')

# Common NCU invocation knobs. The binaries each run 10 warmups + 100 timed
# iterations of the kernel; --launch-skip 15 lands us in the steady-state
# timed phase.
NCU_BASE_ARGS=(
    --force
    --kernel-name regex:"SinglePrefill"
    --launch-skip 15
    --launch-count 1
)

# ----------------------------------------------------------------------------
# Per-run CSV collection. Each (config, backend) run produces one raw NCU CSV
# at $OUT_DIR/<config>__<backend>.csv; the python renderer later parses these
# (kernel-name column contains commas inside quoted strings, so we defer CSV
# parsing to a csv-aware reader).
# ----------------------------------------------------------------------------
SUMMARY_CSV="$OUT_DIR/summary.csv"

run_ncu_csv() {
    local backend="$1"; shift
    local config_label="$1"; shift
    local bin="$1"; shift
    # remaining args are the binary's positional config args

    local raw_csv="$OUT_DIR/${config_label}__${backend}.csv"
    # Filter to lines that start with a quote so we drop the target binary's
    # own stdout that NCU interleaves into its CSV stream.
    ncu "${NCU_BASE_ARGS[@]}" --metrics "$METRICS" --csv "$bin" "$@" 2>/dev/null \
        | grep '^"' > "$raw_csv" || true
}

# Map a config string like "1024 32 8 1" to a short label like "S1024_Hq32_Hkv8_C".
config_label() {
    local s=$1 hq=$2 hkv=$3 c=$4
    local cstr
    if [ "$c" = "1" ]; then cstr="C"; else cstr="NC"; fi
    echo "S${s}_Hq${hq}_Hkv${hkv}_${cstr}"
}

# ----------------------------------------------------------------------------
# Sweep
# ----------------------------------------------------------------------------
total=$((${#CONFIGS[@]} * 2))
idx=0
echo ""
for cfg in "${CONFIGS[@]}"; do
    # shellcheck disable=SC2086
    set -- $cfg
    s=$1 hq=$2 hkv=$3 c=$4
    label=$(config_label "$s" "$hq" "$hkv" "$c")

    # FlashInfer example only takes (S, Hq, Hkv) and is always causal.
    # For non-causal rows skip the FlashInfer run.
    if [ "$c" = "1" ] || [ "$c" = "causal-only-flashinfer" ]; then
        idx=$((idx + 1))
        echo "[$idx/$total] $label : FlashInfer"
        run_ncu_csv "flashinfer" "$label" "./$FLASHINFER_BIN" "$s" "$hq" "$hkv"
    fi

    idx=$((idx + 1))
    echo "[$idx/$total] $label : CuTe dispatch"
    run_ncu_csv "cute" "$label" "./$CUTE_BIN" "$s" "$hq" "$hkv" "$c"
done

# ----------------------------------------------------------------------------
# Full .ncu-rep for the baseline config (S=1024, Hq=32, Hkv=8, causal), one
# per backend, so the source view + full rule set is available offline.
# ----------------------------------------------------------------------------
echo ""
echo "[report] full NCU reports for baseline (S=1024 Hq=32 Hkv=8 causal)"
ncu --set full --force \
    --kernel-name regex:"SinglePrefill" \
    --launch-skip 15 --launch-count 1 \
    --import-source yes \
    -o "$OUT_DIR/baseline_flashinfer" \
    "./$FLASHINFER_BIN" 1024 32 8 >/dev/null 2>&1 || true
ncu --set full --force \
    --kernel-name regex:"SinglePrefill" \
    --launch-skip 15 --launch-count 1 \
    --import-source yes \
    -o "$OUT_DIR/baseline_cute" \
    "./$CUTE_BIN" 1024 32 8 1 >/dev/null 2>&1 || true

# ----------------------------------------------------------------------------
# Pretty-printed side-by-side comparison table. Defers to a csv-aware python
# renderer because the NCU "Kernel Name" column contains commas inside its
# quoted mangled-C++ name (e.g. SinglePrefillWithKVCacheKernel<..., __half,
# __half, ...>), which would shift columns in a naive awk -F',' split.
# ----------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="$OUT_DIR" SUMMARY_CSV="$SUMMARY_CSV" \
    python3 "$SCRIPT_DIR/render_ncu_compare.py"
