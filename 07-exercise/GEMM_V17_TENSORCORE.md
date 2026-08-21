# v17: TF32 tensor cores, and what they are actually worth

## The question

v16 reached 88-100% of cuBLAS SGEMM without ever touching a tensor core, and
profiling showed why that was the right comparison: cuBLAS's own kernel for
this problem, `ampere_sgemm_128x64_nn`, is FMA-pipeline bound at 57.5% and
executes FADD/FMUL/FMAD. Neither side was using the tensor cores. v17 asks what
happens when one side does.

## Setup

- GPU: NVIDIA GeForce RTX 4080 SUPER (compute capability 8.9, 80 SMs)
- Build: `nvcc -O3 -arch=sm_89 -std=c++17 -lcublas`
- Timing: CUDA events, 5 warm-up launches, best of 3 timed rounds
- References: `cublasSgemm` under both `CUBLAS_DEFAULT_MATH` and
  `CUBLAS_TF32_TENSOR_OP_MATH`, in the same process on the same buffers

## The precision caveat, first

This is not a free speedup and v17 is not a drop-in replacement for v16. TF32
keeps FP32's 8-bit exponent but truncates the mantissa from 23 bits to 10, so
every input is rounded before it reaches the multiplier. Products still
accumulate in FP32.

Measured maximum relative deviation from the FP32 cuBLAS result:

| M = N = K | cuBLAS TF32 | v17 |
|---|---:|---:|
| 1024 | 3.31e-03 | 3.31e-03 |
| 4096 | 7.28e-03 | 7.28e-03 |
| 8192 | 1.08e-02 | 1.08e-02 |

v17's error is identical to cuBLAS TF32's at every size, which is a useful
correctness signal in itself: both round the same inputs the same way, so the
kernel is not introducing error of its own. But ~1e-2 at 8192 against v16's
7e-5 is the real cost. `cublasSgemm` does not enable TF32 by default for
exactly this reason.

## Result

| M = N = K | cuBLAS FP32 | v16 (FP32) | cuBLAS TF32 | v17 (TF32) | v17 vs cuBLAS TF32 |
|---|---:|---:|---:|---:|---:|
| 512 | 14.77 | 14.60 | 23.79 | 15.03 | 0.65x |
| 1024 | 25.64 | 24.09 | 35.07 | 27.13 | 0.77x |
| 2048 | 31.35 | 29.53 | 37.42 | 34.92 | **0.93x** |
| 4096 | 33.38 | 31.33 | 42.68 | 35.87 | 0.82x |
| 8192 | 36.24 | 31.77 | 47.50 | 36.93 | 0.78x |

(TFLOP/s; higher is better.)

Two things stand out.

**The tensor cores are worth less here than the headline numbers suggest.**
Going from v16 to v17 buys 13% at 1024^3 (24.09 -> 27.13) and 16% at 8192^3.
cuBLAS gets more from them - 1.31x at 8192^3 - but even for cuBLAS this is
nowhere near the 4x-8x that tensor-core marketing figures imply. TF32 with FP32
accumulate on a GeForce Ada part is roughly a 2x-rate pipeline over FFMA, and a
GEMM this size cannot keep it saturated.

**v17 beats cuBLAS FP32 but loses to cuBLAS TF32.** At every size it lands
101-107% of the FP32 kernel, so the tensor cores do pay for themselves against
the baseline v16 was competing with. Against a cuBLAS that is also using them,
it reaches 65-93%.

## Why v17 does not match cuBLAS TF32

Nsight Compute on the 1024^3 kernels. The last column is the `128x64` variant
with the larger `64x32` warp tile, which has the better mma-to-load ratio and
is nevertheless slower - it is in the table because it shows what the binding
constraint is:

| Metric | v16 (FP32) | v17 dispatched (`64x64 w32x32`) | v17 `128x64 w64x32` |
|---|---:|---:|---:|
| Duration | 93.2 us | **83.5 us** | 92.3 us |
| Highest-utilized pipeline | FMA, 57.6% | **Tensor, 34.7%** | Tensor, 30.4% |
| Executed instructions | 37.5M | - | **11.1M** |
| Registers per thread | 161 | **128** | 198 |
| Achieved occupancy | 13.7% | **24.7%** | 12.6% |

The tensor path does exactly what it should to the instruction count: 11.1M
against v16's 37.5M, a 3.4x reduction, because one `mma` replaces a block of
FFMAs. But the tensor pipeline is only 30-35% busy. The kernel is not short of
arithmetic to do; it is short of warps to issue it from.

The cause is register pressure. A wmma accumulator fragment is 8 registers, and
the `64x32` warp tile needs eight of them plus the operand fragments and the
pipeline's staging registers, landing at 198 registers per thread - 2 blocks
per SM and 12.6% occupancy, about two warps per scheduler. NCU's stall
breakdown is consistent: 3.2 cycles per warp waiting on a math pipeline, which
is what "not enough independent work in flight to cover mma latency" looks
like. Halving the warp tile to `32x32` cuts the accumulator to four fragments,
brings registers down to 128 and occupancy up to 24.7%, and wins by 10% despite
issuing one shared-memory load per mma instead of one per two.

Forcing the issue does not work. Raising the `__launch_bounds__` minimum-blocks
hint to squeeze registers makes things dramatically worse once ptxas starts
spilling:

| Variant | 1024^3 | 4096^3 |
|---|---:|---:|
| `128x64x16 w64x32`, default | 84.7 us | 4038 us |
| same, min 4 blocks/SM | 95.9 us | 4046 us |
| same, min 6 blocks/SM | 488.2 us | 29186 us |
| `64x64x16 w32x32`, min 8 blocks/SM | 234.0 us | 13942 us |

The tiling sweep tells the same story from the other side: the shapes that win
are the ones with the *smallest* warp tiles, `64x64` with a 32x32 warp tile,
even though they have a worse mma-to-shared-load ratio. Parallelism beats
arithmetic intensity here, the opposite of the v16 result, and only at 4096^3
and above does the larger `128x128 w64x64` tile take over.

The deeper limitation is the wmma API itself. A TF32 `load_matrix_sync` from a
row-major shared tile has to gather each lane's four fragment elements from
four non-contiguous addresses, so it lowers to four `LDS.32` instructions where
a purpose-built layout would need one `LDS.128`. That is both the register
pressure and the instruction overhead. Closing the remaining gap means dropping
to explicit `mma.sync.m16n8k8` with a swizzled, fragment-major shared layout so
each operand load is a single vectorized instruction - which is what CUTLASS
does and what `06-tensorcore/` has the building blocks for.

## Practical reading

- If you need FP32 accuracy, v16 is the kernel; tensor cores are not available
  to you at this precision and the FP32 gap to cuBLAS is ~0-12%, not a
  math-unit problem.
- If ~1e-2 relative error is acceptable (typical for neural-network inference,
  not for linear solvers), TF32 is worth 13-16% via v17, or 31-36% via
  `cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH)` - which is one line
  and beats both of my kernels.
- The honest summary of v17 is that it demonstrates the mechanism and the
  trade-off, and it does beat cuBLAS FP32, but for TF32 work cuBLAS is still
  the better choice.

## Reproduction

```bash
make 07-exercise/gemm_v17_tf32_tensorcore

# Full candidate sweep against both cuBLAS math modes.
env LD_LIBRARY_PATH=/usr/lib/wsl/lib \
  ./bin/07-exercise/gemm_v17_tf32_tensorcore 1024 1024 1024 50

# Any shape: [M] [N] [K] [repetitions]
env LD_LIBRARY_PATH=/usr/lib/wsl/lib \
  ./bin/07-exercise/gemm_v17_tf32_tensorcore 4096 4096 4096 20

# Profile the dispatched kernel only.
nvcc -O3 -arch=sm_89 -std=c++17 -lineinfo -Icommon \
  -o bin/07-exercise/gemm_v17_tf32_tensorcore \
  07-exercise/gemm_v17_tf32_tensorcore.cu -lcublas
env LD_LIBRARY_PATH=/usr/lib/wsl/lib ncu --set full --launch-count 1 \
  --kernel-name regex:gemm_tf32 \
  --log-file 07-exercise/gemm_v17_tf32_tensorcore_1024x1024x1024_ncu_report.txt \
  --force-overwrite ./bin/07-exercise/gemm_v17_tf32_tensorcore 1024 1024 1024 2
```
