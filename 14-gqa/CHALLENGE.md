# GEMM Optimization Challenge

This file covers standalone GEMM optimization. After completing it, continue
with [GQA_OPTIMIZATION_CHALLENGE.md](GQA_OPTIMIZATION_CHALLENGE.md), which
turns the v3 GEMM into progressively fused grouped-query attention.

This chapter turns `gqa_v1.cu` into an incremental CUDA optimization exercise.
Every version keeps row-major `C[M,N] = A[M,K] * B[K,N]` and the same CLI:

```bash
make gqa_v1
./bin/14-gqa/gqa_v1 1024 1024 1024
```

Build a later puzzle by replacing the target name. Search for `PUZZLE` in its
source before starting. Puzzle defaults are safe and compile, but are not
necessarily correct or fast. Solve correctness first, then profile. Do not
compare timings until verification passes.

## Progression

| Version | Major optimization | Bottleneck addressed | New concept | Main puzzles |
|---|---|---|---|---|
| `gqa_v1` | Baseline, one thread/output | Establishes correctness and exposes repeated global loads | 2-D thread-to-output mapping; scale-aware verification | Complete reference |
| `gqa_v2_shared_tiling` | Shared-memory tiling | Every input is reread from DRAM by many neighboring threads | Cooperative tile loading, reuse, barriers, boundary zero-fill | Global load coordinates; barrier placement |
| `gqa_v3_register_tiling` | Per-thread register tile | Shared-memory bandwidth and instruction overhead per output | Thread coarsening; one thread accumulates multiple rows | Output-row mapping; accumulator update |
| `gqa_v4_2d_register_tiling` | 2-D register tile | Insufficient data reuse within a thread | Outer-product microkernel; register-resident `TM x TN` accumulators | Register fragments; outer-product indexing |
| `gqa_v5_warp_tiling` | Explicit warp tiles | Weak control over locality and warp-level work placement | Lane/warp decomposition; block tile composed from warp tiles | Warp coordinates; lane microtile coordinates |
| `gqa_v6_double_buffer` | Double-buffered shared memory | Load/compute phases serialize and repeatedly reuse one buffer | Ping-pong buffers; prologue/steady-state/epilogue pipeline | Read/write stage selection; prefetch order |
| `gqa_v7_cp_async` | Asynchronous global-to-shared copies | Load instructions consume registers and cannot overlap well | `cp.async`, commit/wait groups, alignment requirements | 16-byte copy ownership; wait/barrier protocol |
| `gqa_v8_vectorized` | Vectorized, padded shared layout | Scalar memory instruction count and shared-memory bank pressure | `float4` transactions, alignment, shared-memory padding | Vector coordinates; guarded tail path |

## Recommended workflow for every version

1. Read only the new version and compare it with the preceding one.
2. Fill one `PUZZLE` at a time and test small rectangular shapes such as
   `37 53 29`; square-only tests hide indexing mistakes.
3. Test `1024 1024 1024`, then collect Nsight Compute metrics.
4. Record kernel time, achieved memory bandwidth, FLOP/s, occupancy, global
   load efficiency, and shared-memory bank conflicts.
5. Explain the result before moving on. A lower time caused by incorrect work
   is not an optimization.

## Expected performance story

V2 should sharply reduce global-memory traffic. V3 and V4 increase arithmetic
work per thread and reuse shared operands, at the cost of register pressure.
V5 makes locality and scheduling explicit. V6 first makes pipeline state and
buffer ownership explicit; with ordinary synchronous loads it may provide
little or no speedup by itself. V7 supplies the asynchronous operation needed
to overlap movement with math, although synchronization and occupancy can
erase the gain. V8 reduces instruction count and bank conflicts. Exact
improvements depend on matrix shape, GPU architecture, register allocation,
and compiler decisions.

The final lesson is measurement: each technique is a hypothesis, not a
guaranteed speedup. Inspect generated code and profiler counters when a stage
does not behave as expected.
