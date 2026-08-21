#!/bin/bash
# Run all benchmarks and generate comparison table
# Results saved to build/benchmark_results.txt

RESULTS_FILE="build/benchmark_results.txt"
mkdir -p build

echo "CUDA Tutorial Benchmark Results" > "$RESULTS_FILE"
echo "===============================" >> "$RESULTS_FILE"
echo "" >> "$RESULTS_FILE"

run_and_log() {
    local name=$1
    local binary=$2
    echo "Running $name..."
    echo "--- $name ---" >> "$RESULTS_FILE"
    bin/$binary >> "$RESULTS_FILE" 2>&1
    echo "" >> "$RESULTS_FILE"
}

run_and_log "vector_add" "01-introduction/01-vector-add/vector_add"
run_and_log "matmul_naive" "01-introduction/02-matrix-multiply-naive/matmul_naive"
run_and_log "tiled_matmul" "04-optimization-techniques/05-tiled-matrix-multiply/tiled_matmul"
run_and_log "tensor_core_wmma" "05-advanced/01-tensor-cores/tensor_core_wmma"
run_and_log "wmma_gemm" "06-tensorcore/wmma_gemm"
run_and_log "inline_ptx_gemm" "06-tensorcore/inline_ptx_gemm"
run_and_log "compare_wmma_mma" "06-tensorcore/compare_wmma_mma"
run_and_log "global_memory_bandwidth" "03-memory-hierarchy/01-global-memory/global_memory_bandwidth"
run_and_log "shared_memory" "03-memory-hierarchy/02-shared-memory/shared_memory_basics"
run_and_log "coalesced" "03-memory-hierarchy/03-coalesced-access/coalesced_vs_strided"
run_and_log "bank_conflicts" "03-memory-hierarchy/04-bank-conflicts/bank_conflict_demo"
run_and_log "occupancy" "04-optimization-techniques/01-occupancy/occupancy_calculator"
run_and_log "warp_divergence" "04-optimization-techniques/02-warp-divergence/warp_divergence"
run_and_log "streams" "04-optimization-techniques/03-streams/stream_demo"
run_and_log "atomics" "04-optimization-techniques/04-atomics/atomics_demo"

echo "All benchmarks complete. Results saved to $RESULTS_FILE"
