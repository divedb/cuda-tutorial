# NVIDIA Hopper architecture demos (no CUTLASS)

This chapter contains small, independent CUDA programs for the major
programmer-visible additions in Hopper (compute capability 9.0).  No example
uses CUTLASS.  Each directory has a README explaining the mechanism and the
important restrictions.

| Demo | Hopper feature | What it proves |
|---|---|---|
| `01-thread-block-clusters` | Thread-block clusters | blocks are co-scheduled and can synchronize as a cluster |
| `02-distributed-shared-memory` | Distributed shared memory (DSM) | a block directly reads another block's shared memory |
| `03-tma-copy` | Tensor Memory Accelerator (TMA) | one thread launches an asynchronous 2-D tensor transfer into shared memory |
| `04-wgmma` | Warp-group MMA | 128 threads collectively issue asynchronous Tensor Core MMA |
| `05-dpx` | DPX instructions | fused integer min/max/add operations used by dynamic programming |
| `06-fp8` | FP8 (`E4M3` and `E5M2`) | hardware-supported 8-bit floating-point conversion and packed storage |
| `07-ping-pong` | Warp-group specialization | one producer and two consumers alternate over two shared-memory stages |
| `08-mbarrier` | Asynchronous transaction barriers | explicit arrival, parity wait, and reuse across phases |
| `09-syncthreads-lowering` | Barrier code generation | proves that `__syncthreads()` lowers to `bar.sync`, not `mbarrier` |

## Requirements

- Linux or WSL2 for building
- CUDA Toolkit 12.0 or newer (12.3+ recommended)
- H100/H200 or another SM90a GPU to run every demo
- A recent NVIDIA driver compatible with the selected toolkit

H100 and H200 are both compute capability 9.0.  `sm_90a` is deliberately used
because WGMMA and several PTX instructions are architecture-specific; binaries
built this way are not forward-compatible with a different major architecture.

## Build

From the repository root:

```bash
make 10-hopper/01-thread-block-clusters/cluster_sync
make 10-hopper/02-distributed-shared-memory/dsm_histogram
make 10-hopper/03-tma-copy/tma_copy
make 10-hopper/04-wgmma/wgmma
make 10-hopper/05-dpx/dpx
make 10-hopper/06-fp8/fp8
make 10-hopper/07-ping-pong/ping_pong
make 10-hopper/08-mbarrier/mbarrier
make 10-hopper/09-syncthreads-lowering/syncthreads_lowering
```

To compile and run all demos without touching the rest of the tutorial:

```bash
./10-hopper/run_all.sh
```

## Batch validation on H100/H200

```bash
./10-hopper/run_all.sh
```

Every executable checks the device capability before launching and exits with
a clear `SKIPPED` message on non-Hopper hardware.  A successful Hopper run ends
with `PASSED`.  The WGMMA and TMA examples are intentionally small correctness
demos, not tuned GEMM or copy benchmarks.

## Scope

Hopper also adds system-level capabilities such as confidential computing,
NVLink Switch System, MIG changes, and new HBM/L2 configurations.  Those
cannot be meaningfully isolated in a portable CUDA kernel and are therefore
described here but not represented as artificial microbenchmarks.  The demos
focus on features exposed directly to CUDA C++/PTX programmers.
