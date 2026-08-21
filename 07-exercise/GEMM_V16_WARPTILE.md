# v16: warp-tiled SGEMM at cuBLAS speed

## Setup

- GPU: NVIDIA GeForce RTX 4080 SUPER (compute capability 8.9, 80 SMs)
- Problem: row-major FP32 `C = alpha * A * B + beta * C`
- Build: `nvcc -O3 -arch=sm_89 -std=c++17 -lcublas`
- Timing: CUDA events, 5 warm-up launches, best of 3 timed rounds
- Reference: `cublasSgemm` in the same process, on the same buffers

Unlike v1-v15, this file is self-benchmarking: it runs cuBLAS and every
candidate tiling back to back, verifies each against the cuBLAS result, and
prints time, throughput, ratio, and maximum relative error. All numbers below
come from that harness rather than from separate `ncu` runs, so they include
launch overhead the way a caller would see it.

## Result

| M = N = K | cuBLAS | v16 | ratio |
|---|---:|---:|---:|
| 512 | 18.09 us / 14.84 TFLOP/s | 18.40 us / 14.59 TFLOP/s | 0.98x |
| 1024 | 83.49 us / 25.72 TFLOP/s | 88.84 us / 24.17 TFLOP/s | 0.94x |
| 2048 | 528.4 us / 32.51 TFLOP/s | 580.1 us / 29.61 TFLOP/s | 0.91x |
| 3072 | 1829 us / 31.70 TFLOP/s | 1834 us / 31.61 TFLOP/s | **1.00x** |
| 4096 | 4183 us / 32.86 TFLOP/s | 4395 us / 31.27 TFLOP/s | 0.95x |
| 8192 | 30296 us / 36.29 TFLOP/s | 34447 us / 31.92 TFLOP/s | 0.88x |

For context, the best kernel of the previous series (v11) ran 1024^3 in
125.7 us at 17.09 TFLOP/s, or 66% of cuBLAS. v16 runs the same problem in
88.8 us at 24.17 TFLOP/s.

Shapes that are not multiples of the block tile are handled by the same fast
kernel (see "Edges" below) rather than by a fallback:

| Shape | cuBLAS | v16 | v3-style bounds-checked kernel |
|---|---:|---:|---:|
| 4000^3 | 4182 us | 4205 us (**0.99x**) | 8241 us (0.51x) |
| 1000^3 | 80.0 us | 104.8 us (0.76x) | 179.2 us (0.45x) |
| 129 x 4096 x 260 | 18.2 us | 35.1 us (0.52x) | 38.3 us (0.47x) |
| 1023 x 1025 x 1021 | 92.3 us | 185.6 us (0.50x) | 185.6 us (0.50x) |

Maximum relative error against cuBLAS across every shape tested is 7e-5, which
is ordinary FP32 reassociation: the kernels sum the K terms in a different
order than cuBLAS does.

## What the kernel does

The block tile, the warp tile, and the thread tile form three nested levels,
which is the structure cuBLAS and CUTLASS use and the main thing v9-v15 were
missing.

**Warp tile.** A block of `BM x BN` outputs is cut into `WM x WN` slabs, one
per warp, and each slab is walked as `WMITER x WNITER` sub-tiles in which a
lane owns a `TM x TN` fragment. Because a warp's 32 lanes cover a contiguous
`WSUBM x WSUBN` rectangle, one step of the inner loop reads a single 128-byte
row segment of the shared B tile - conflict free - and the fragments it feeds
are reused across all `TM` rows. The sub-tile split is what keeps the
accumulator big without the register blowup that made v10's flat 8x8 fragment
spill: v16 holds 32 accumulators in 161 registers where v10 needed 150
registers for the same job and still had 50% excess global sectors.

**Transposed A tile.** Shared memory holds A as `a_tile[k][m]`. The global load
reads a float4 along k and scatters it as four stores, which costs four shared
stores per thread per tile but turns every A fragment read in the inner loop
into an `LDS.128` instead of `TM` strided scalar loads.

**Vectorized everything.** Global loads, shared stores of B, fragment reads,
and C stores are all 16-byte accesses. This is why the fast path requires the
row strides `K` and `N` to be multiples of four floats.

**Software pipelining.** This is the single largest win in the whole series.
The loads for tile `t+1` are issued into registers *before* the math for tile
`t`, and land in a second shared buffer afterwards, so global latency overlaps
a full tile of FMAs and only one barrier per iteration remains. On the
otherwise identical kernel this moved 1024^3 from 102.6 us to 88.6 us
(0.81x -> 0.94x of cuBLAS); on the `128x128x8` tiling it moved 146.2 us to
90.0 us.

**L2 rasterization.** Blocks are numbered in column-major groups of 8 tile rows
rather than row-major, so the blocks resident at any moment cover a compact
region of C and share far more A and B lines in L2. Worth ~6% at 8192^3
(0.80x -> 0.86x) and neutral below 4096^3, where the working set fits L2
anyway.

**Edges.** A trailing tile that would hang off the right or bottom edge is slid
back so it ends exactly at the matrix edge. Every load therefore stays in
bounds and fully vectorized, with no predication in the inner loop; the tile
just recomputes the overlap with its neighbour, and its epilogue skips the
outputs that neighbour owns, so each element is still written exactly once and
there is no race. Only the K remainder needs separate treatment - K is a
reduction, so a tile there cannot be slid back without double counting - and
that leftover of fewer than `BK` steps is accumulated over C afterwards with
`beta = 1`. This is why 4000^3 runs at 0.99x while the old fallback path
managed 0.51x.

**Dispatch.** `sgemm_v16` picks the tiling from the shape. A `128x128` tile has
the best compute-to-load ratio but produces four times fewer blocks than a
`64x64` one, so it is used only when the grid is at least ~12 waves deep;
otherwise `128x64`, and `64x64` for small problems. Shapes whose strides are
not 16-byte aligned fall through to the bounds-checked kernel.

## What did not work

**Split-K.** cuBLAS launches `ampere_sgemm_128x64_nn` with a grid of
`(8, 16, 5)` at 1024^3 - the z dimension is a split of K - so this looked like
the obvious way to fill the 16 SMs that a 64-block grid leaves idle. It loses
here, as it did in v10 and v15:

| Kernel | 1024^3 |
|---|---:|
| no split | 102.6 us |
| split-K 2 | 114.9 us |
| split-K 3 | 125.0 us |
| split-K 5 | 127.1 us |

The reason is that the reduction is not free. Every extra slice writes another
full `M x N` of partial results: at 1024^3 that is 4 MB of atomic traffic per
slice against a kernel that only runs for ~100 us, plus the `cudaMemset` that
has to zero C first. Split-5 makes the grid exactly `4 x 80` blocks and buys
back the ~20% of idle SMs, but pays about 40 us for it. The `atomicAdd`
epilogue also gives up the vectorized store.

**Occupancy.** The winning kernel achieves 13.7% occupancy - 161 registers per
thread, 3 blocks per SM by register limit, and only 1.6 blocks per SM on
average because 128 blocks land on 80 SMs. Every attempt to raise occupancy by
shrinking the fragment lost time: the `128x64x16 w32x32 t4x4 (256t)` variant
has twice the warps and runs 108.0 us against 89.7 us. The kernel is limited by
instruction-level parallelism inside a thread, not by having too few threads,
which is exactly why the large-accumulator SASS pattern observed in cuBLAS is
the right thing to copy.

**Bigger block tiles.** `256x128x16` was 189.6 us at 1024^3 (0.44x): 64 output
tiles over 80 SMs is already too few blocks, and doubling the tile halves them
again. `128x128x32` double-buffered needs 64 KB of shared memory and exceeds
the 48 KB static limit outright.

## Where the remaining gap is

At 1024^3 the grid is 128 blocks on 80 SMs, so some SMs get two blocks and some
get one, and the whole kernel waits for the SMs doing double duty. That
quantization alone accounts for most of the 6% gap - the per-SM inner loop is
already at cuBLAS parity, which is why 3072^3, where the grid divides evenly,
lands at 1.00x.

At 8192^3 (0.88x) the story is different: 256 MB per matrix against 64 MB of L2
means the kernel is fighting for DRAM bandwidth, and cuBLAS reaches 36.3
TFLOP/s where v16 reaches 31.9. Closing that needs a larger block tile than the
48 KB static shared-memory limit allows, i.e. an opt-in dynamic shared-memory
allocation plus the deeper `cp.async` pipeline that goes with it.

Shapes with a non-multiple-of-4 row stride (`1023 x 1025 x 1021`) drop to the
bounds-checked kernel at 0.50x. Supporting them at speed means a scalar-load
variant of the tile loader, which is a straightforward but separate exercise.

## Reproduction

```bash
make 07-exercise/gemm_v16_warptile

# Full candidate sweep with verification against cuBLAS.
env LD_LIBRARY_PATH=/usr/lib/wsl/lib ./bin/07-exercise/gemm_v16_warptile 1024 1024 1024 50

# Any shape: ./gemm_v16_warptile [M] [N] [K] [repetitions]
env LD_LIBRARY_PATH=/usr/lib/wsl/lib ./bin/07-exercise/gemm_v16_warptile 4000 4000 4000 20

# Profile the dispatched kernel only.
nvcc -O3 -arch=sm_89 -std=c++17 -lineinfo -Icommon \
  -o bin/07-exercise/gemm_v16_warptile 07-exercise/gemm_v16_warptile.cu -lcublas
env LD_LIBRARY_PATH=/usr/lib/wsl/lib ncu --set full --import-source yes \
  --launch-count 1 --kernel-name regex:gemm_warptile_pipelined \
  --log-file 07-exercise/gemm_v16_warptile_1024x1024x1024_ncu_report.txt \
  --force-overwrite ./bin/07-exercise/gemm_v16_warptile 1024 1024 1024 2
```

The explicit WSL loader path avoids accidentally loading a non-WSL `libcuda.so`
from the workspace environment.
