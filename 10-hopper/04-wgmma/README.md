# Warp-group matrix multiply-accumulate (WGMMA)

Hopper introduces asynchronous GMMA Tensor Core instructions operated by a
**warp group**: four adjacent warps, or 128 threads. Compared with warp-level
MMA, WGMMA computes larger tiles, takes operands through shared-memory
descriptors, and lets software group and pipeline outstanding operations.

`wgmma.cu` builds the repository's annotated, CUTLASS-free FP16 x FP16 -> FP32
implementation as its own chapter target. The kernel cooperatively stages
operands in shared memory, constructs SM90 descriptors, issues
`wgmma.mma_async.m64n8k16.f32.f16.f16`, commits the group, waits for it, and
checks the result against a CPU GEMM.

```bash
make 10-hopper/04-wgmma/wgmma
./bin/10-hopper/04-wgmma/wgmma
```

All 128 threads must execute the WGMMA fence, MMA, commit, and wait operations
convergently. Descriptor layouts and shared-memory swizzles must exactly match
the physical operand layout. This minimal example favors visibility over the
multi-stage producer/consumer specialization used by tuned kernels.

The final line is `WGMMA GEMM: PASSED` when the maximum absolute error against
the CPU reference remains below the demo's FP16 tolerance.
