# NCU Analysis: WMMA vs MMA Tensor Core GEMM

This document accompanies the three artifacts in `06-tensorcore/`:

| File | Role |
|------|------|
| `wmma_gemm.cu`        | Standalone WMMA kernel (`nvcuda::wmma`, m16n16k16) — the *high-level* API. |
| `inline_ptx_gemm.cu`  | Standalone MMA kernel (`mma.sync.aligned.m16n8k16` PTX) — the *low-level* API. |
| `compare_wmma_mma.cu` | Single binary that runs both kernels on identical inputs for side-by-side timing and NCU capture. |

The goal of the study is to quantify the **programmability vs. control** trade-off
between the two ways of driving the Tensor Cores on Ampere/Ada (sm_80+):

- **WMMA** hides the per-lane register layout, the `ldmatrix` addressing, and the
  `.trans` shuffles behind an opaque `fragment<>` type. The compiler chooses the
  lowering.
- **MMA** forces the programmer to do all of that explicitly but exposes every
  instruction, enabling custom shuffles, async pipelines (`mbarrier`, `wgmma`),
  and tight register scheduling.

## How to reproduce

```bash
# 1. Build everything with -lineinfo (so the NCU source view works).
make profile

# 2. Run the side-by-side comparison (TFLOP/s table to stdout).
make run_06-tensorcore/compare_wmma_mma

# 3. Generate the NCU report + CSV under build/.
./scripts/profile_ncu_wmma_vs_mma.sh

# 4. Open the interactive report.
ncu-ui build/ncu_wmma_vs_mma.ncu-rep
```

The CSV (`build/ncu_wmma_vs_mma_metrics.csv`) has one row per (kernel launch,
metric) pair and is the easiest input for the tables below.

## What each metric means

| Metric | Why it matters for WMMA vs MMA |
|--------|--------------------------------|
| `sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed` | % of cycles the HMMA (FP16 Tensor Core) pipe is busy. **The primary efficiency number.** If WMMA and MMA are doing the same FLOPs, the kernel with the higher number is wasting fewer cycles on non-Tensor-Core work. |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed` | Overall SM issue throughput. Caps the achievable HMMA%. |
| `dram__throughput.avg.pct_of_peak_sustained_elapsed` | HBM/GDDR pressure. Both kernels share an identical global-memory load pattern (cooperative row-major staging), so this should be very close. A large gap means one kernel is re-reading data the other cached. |
| `l1tex__throughput.avg.pct_of_peak_sustained_elapsed` | Shared-memory + L1 pressure. MMA typically scores slightly higher here because `ldmatrix.x4` is denser per instruction than what the WMMA loader emits. |
| `lts__throughput.avg.pct_of_peak_sustained_elapsed` | L2 pressure. Useful sanity check; should track `dram__throughput`. |
| `sm__warps_active.avg.pct_of_peak_sustained_active` | Achieved occupancy. Both kernels should be similar (same CTA size, same register budget); a divergence hints that one variant spilled registers. |
| `smsp__inst_executed_pipe_tensor_op_hmma.sum` | Total HMMA warp instructions. **Must match across WMMA and MMA** for the comparison to be fair — this is the denominator when reasoning about Tensor Core utilization. |
| `smsp__inst_executed_pipe_lsu.sum` | Total load/store warp instructions. The lower this is *per HMMA*, the more efficient the data feeding. |
| `sm__inst_executed_op_ldsm.sum` | Number of `ldmatrix` instructions executed. Direct evidence of the load strategy. |
| `smsp__average_warp_latency_issue_stalled_long_scoreboard.ratio` | Cycles waiting on a global/L1 scoreboard dependency per issued instruction. The dominant stall class for both these didactic kernels. **This is where MMA usually wins** because the programmer can overlap the next `ldmatrix` with the current `mma.sync`. |
| `smsp__average_warp_latency_issue_stalled_short_scoreboard.ratio` | Cycles waiting on a register / intra-warp dependency. Often rises for MMA because the per-lane register mapping is more exposed. |
| `smsp__average_warps_active_per_issue_active.ratio` | Average eligible warps per issue cycle. The achieved-latency-hiding number. |

## Expected qualitative outcome

For the **didactic** kernels in this directory (no double-buffering, no K-unroll,
no software pipelining), expect:

1. **TFLOP/s within ~5–15 %** of each other. Both are dominated by the
   shared-memory -> register load latency, not by the MMA / WMMA instruction
   itself. This is the single most important fact to internalize: **the API
   choice barely matters until you overlap load and compute.**
2. **Tensor Core (HMMA) utilization < 10 %** at the default 256³ size on a
   big GPU. The grid is too small to fill the SMs. Re-run with `M=N=K=2048`
   (edit `compare_wmma_mma.cu`) to push utilization past 30 %.
3. **Long-scoreboard stalls dominate** for both kernels. This is the smoking
   gun: the warps spend most of their time waiting for `smem_A`/`smem_B`
   loads to come back, not issuing HMMA.
4. **MMA issues slightly fewer LSU instructions per HMMA** because `ldmatrix`
   is denser than the WMMA loader's lowering. The gap is small but visible in
   `smsp__inst_executed_pipe_lsu.sum / smsp__inst_executed_pipe_tensor_op_hmma.sum`.
5. **WMMA source lines are dramatically shorter** (compare the load+mma+store
   block in `wmma_gemm.cu` vs `inline_ptx_gemm.cu`). That is the productivity
   win being traded away.

The real separation between WMMA and MMA shows up only after you start
overlapping stages (double-buffered shared memory, `wgmma.mma_async` on Hopper,
`cp.async` on Ampere). MMA gives you the hooks to do that; WMMA does not. See
`hopper_wgmma_gemm.cu` for the next step in that progression.

## Fill-in template

Replace the `—` cells after running the script on your hardware.

### Throughput and utilization

| Metric | WMMA (m16n16k16) | MMA (m16n8k16) | Δ (MMA − WMMA) |
|--------|------------------:|---------------:|---------------:|
| Kernel time (ms)                        |  — |  — |  — |
| TFLOP/s                                 |  — |  — |  — |
| `sm__pipe_tensor_op_hmma_cycles_active` |  — |  — |  — |
| `sm__throughput`                        |  — |  — |  — |
| `dram__throughput`                      |  — |  — |  — |
| `l1tex__throughput`                     |  — |  — |  — |
| `lts__throughput`                       |  — |  — |  — |
| `sm__warps_active` (occupancy)          |  — |  — |  — |

### Instruction mix

| Metric | WMMA | MMA | Δ |
|--------|------:|----:|---:|
| `smsp__inst_executed_pipe_tensor_op_hmma.sum` |  — |  — |  — |
| `smsp__inst_executed_pipe_lsu.sum`            |  — |  — |  — |
| `sm__inst_executed_op_ldsm.sum`               |  — |  — |  — |
| LSU per HMMA                                  |  — |  — |  — |
| LDSM per HMMA                                 |  — |  — |  — |

### Stall analysis (cycles per issued instruction)

| Stall reason | WMMA | MMA | Δ |
|--------------|------:|----:|---:|
| `long_scoreboard`  (global/L1 dep)  |  — |  — |  — |
| `short_scoreboard` (register dep)   |  — |  — |  — |
| Eligible warps per issue cycle      |  — |  — |  — |

## Interpretation checklist

After filling the tables, answer the following. The answers form the
"conclusion" of the study:

1. Did both kernels issue the **same number of HMMA instructions**? If not,
   something is wrong with the tiling — fix that before drawing conclusions.
2. Which kernel has higher `sm__pipe_tensor_op_hmma_cycles_active`? Is the gap
   explained by the LSU/HMMA ratio (i.e., MMA fed the Tensor Cores more
   efficiently) or by the long-scoreboard stalls (i.e., MMA hid load latency
   better)?
3. Is the bottleneck the same for both kernels (compute / memory / latency)?
   Use the NCU "Speed of Light" section to confirm.
4. Scale the problem to 2048³ and re-run. Does the WMMA-vs-MMA gap grow,
   shrink, or invert? Why?
5. Based on (4), when would you reach for WMMA, and when would you reach for
   raw MMA / WGMMA PTX?
