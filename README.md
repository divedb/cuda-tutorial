# CUDA Performance Engineering Tutorial

Master CUDA programming with a focus on **performance measurement, profiling, bottleneck analysis, and optimization** — not just correctness.

## Prerequisites

- NVIDIA GPU with Compute Capability 7.0+ (Volta or newer)
- CUDA Toolkit 11.0+ (12.x recommended)
- Nsight Systems (`nsys`) and Nsight Compute (`ncu`)
- C++17 capable compiler

Check your setup:
```bash
nvidia-smi
nvcc --version
nsys --version
ncu --version
```

## Quick Start

```bash
# Build everything (release mode)
make

# Build a specific example
make 01-introduction/00-hello-world/hello_world

# Run it
make run_01-introduction/00-hello-world/hello_world

# Build and run in one step
make run_01-introduction/01-vector-add/vector_add

# Build with profiling flags (lineinfo)
make profile

# Profile with Nsight Systems
make profile_nsys_02-profiling-basics/01-nsight-systems/nsys_demo

# Profile with Nsight Compute
make profile_ncu_02-profiling-basics/02-nsight-compute/ncu_demo

# Run all benchmarks
./scripts/run_benchmarks.sh

# List all available targets
make list
```

## Learning Roadmap

Each phase builds on the previous. **Do not skip profiling exercises** — they are the core of this tutorial.

```
Phase 1: Foundation ──────────────────────────────────────►
  Basics (correctness first)
  │
  └──► Phase 2: Profiling ────────────────────────────────►
       Measure everything (Nsight Systems, Nsight Compute)
       │
       └──► Phase 3: Memory ──────────────────────────────►
            Master the memory hierarchy
            │
            └──► Phase 4: Optimization ───────────────────►
                 Occupancy, divergence, streams, tiling
                 │
                 └──► Phase 5: Advanced ──────────────────►
                      Tensor Cores, CUTLASS, FlashAttention
```

### Phase 1: Foundation (`01-introduction/`)

| Example | File | Key Concepts |
|---------|------|-------------|
| Hello World | `00-hello-world/hello_world.cu` | Grid/block/thread hierarchy, device properties |
| Vector Add | `01-vector-add/vector_add.cu` | Memory coalescing, `__ldg()`, vectorized loads, bandwidth measurement |
| Naive Matmul | `02-matrix-multiply-naive/matmul_naive.cu` | One-thread-per-output, compute intensity, TFLOPS |

**Goal**: Write correct CUDA kernels. Understand the programming model conceptually, **then measure bandwidth**.

**Exercise**: Run `vector_add` and compare the 3 kernel variants. What % of theoretical bandwidth does each achieve? Why?

### Phase 2: Profiling Basics (`02-profiling-basics/`)

| Example | File | Key Concepts |
|---------|------|-------------|
| Nsight Systems | `01-nsight-systems/nsys_demo.cu` | Timeline view, kernel duration, stream concurrency |
| Nsight Compute | `02-nsight-compute/ncu_demo.cu` | Kernel profiling, memory vs compute bound, occupancy |
| Bottleneck Analysis | `03-bottleneck-analysis/bottleneck.cu` | Identifying mem-bound vs compute-bound vs latency-bound kernels |

#### Profiling Workflow

```bash
# 1. Build with profile flags
make profile

# 2. Nsight Systems — high-level timeline
nsys profile --stats=true -o build/nsys_profile ./bin/<target>

# 3. Open the report
nsys-ui build/nsys_profile.qdrep

# 4. Nsight Compute — kernel-level deep dive
ncu --set full -o build/ncu_profile ./bin/<target>

# 5. Open kernel analysis
ncu-ui build/ncu_profile.ncu-rep

# 6. Interactive profiling (live)
ncu --set full --target-processes all ./bin/<target>
```

**What to look for in Nsight Compute:**
- **Memory Throughput**: % of peak theoretical bandwidth
- **Compute Throughput**: % of peak FLOP/s
- **Occupancy**: actual vs theoretical
- **L1/L2 hit rates**: cache utilization
- **Sectors per request**: coalescing efficiency
- **Stall reasons**: why warps are stalled (long scoreboard, wait, etc.)

**Exercise**: Profile `bottleneck.cu` with Nsight Compute. Can you identify which bottleneck each kernel suffers from before looking at the output? Check the "Speed Of Light" roofline chart.

### Phase 3: Memory Hierarchy (`03-memory-hierarchy/`)

| Example | File | Key Concepts |
|---------|------|-------------|
| Global Memory | `01-global-memory/global_memory_bandwidth.cu` | Coalesced vs strided vs random access, bandwidth roofline |
| Shared Memory | `02-shared-memory/shared_memory_basics.cu` | Tree reduction, warp shuffle, shared mem reduction |
| Coalesced Access | `03-coalesced-access/coalesced_vs_strided.cu` | Matrix transpose, shared memory tiling |
| Bank Conflicts | `04-bank-conflicts/bank_conflict_demo.cu` | Shared memory banks, padding, conflict-free strategies |
| Register Pressure | `05-register-pressure/register_pressure.cu` | Register file size, occupancy impact, spilling to local memory |
| PTX Cache Operators | `06-cache-operators/cache_operators.cu` | Explicit `.ca`, `.cg`, and `.cs` load policies, L1/L2 behavior |

#### Memory Hierarchy Diagram

```
                      GPU Chip
┌─────────────────────────────────────────────────┐
│  Registers (8 MB total, 64K per SM)             │
│     │ access: 1 cycle                           │
│  ┌──┴──┐                                        │
│  │ L1  │ cache (128 KB per SM)                  │
│  │     │ + Shared Memory (configurable)         │
│  └──┬──┘                                        │
│     │ access: ~30 cycles                        │
│  ┌──┴──┐                                        │
│  │ L2  │ cache (varies, e.g. 6 MB)             │
│  └──┬──┘                                        │
│     │ access: ~200 cycles                       │
│  ┌──┴───┐                                       │
│  │Global│ DRAM (HBM2/HBM3, ~80 GB/s - 2 TB/s) │
│  │Memory│ access: ~400-800 cycles               │
│  └──────┘                                       │
└─────────────────────────────────────────────────┘
```

**Exercise**: Run `global_memory_bandwidth.cu` and plot bandwidth vs stride. At what stride does bandwidth drop to ~50% of peak? Why? Now run `register_pressure.cu` — at what register count does occupancy drop below 50%?

### Phase 4: Optimization Techniques (`04-optimization-techniques/`)

| Example | File | Key Concepts |
|---------|------|-------------|
| Occupancy | `01-occupancy/occupancy_calculator.cu` | Auto-tuning block size, occupancy vs. per-thread efficiency |
| Warp Divergence | `02-warp-divergence/warp_divergence.cu` | Branching within warps, restructuring |
| CUDA Streams | `03-streams/stream_demo.cu` | Concurrent kernel execution, async transfers, pinned memory |
| Atomics | `04-atomics/atomics_demo.cu` | Contention, shared memory atomics, privatization |
| Tiled Matmul | `05-tiled-matrix-multiply/tiled_matmul.cu` | Shared memory tiling, register blocking |

#### Optimization Checklist

```
□ Are global memory accesses coalesced?
□ Is shared memory being used for reused data?
□ Are bank conflicts minimized?
□ Is occupancy high enough to hide latency?
□ Is warp divergence avoided?
□ Are loops unrolled appropriately?
□ Are CUDA streams used for concurrent operations?
□ Is pinned memory used for host<->device transfers?
□ Are atomics contention-aware?
□ Is the kernel compute-bound or memory-bound? (check with ncu)
```

**Exercise**: Run `tiled_matmul.cu`. Compare the naive, tile16, and tile32 versions in Nsight Compute. Look at:
1. Memory throughput (% of peak)
2. L1 hit rate (how tiling helps)
3. Achieved occupancy
4. Speed of Light roofline chart

### Phase 5: Advanced Topics (`05-advanced/`)

| Example | File | Key Concepts |
|---------|------|-------------|
| Tensor Cores | `01-tensor-cores/tensor_core_wmma.cu` | WMMA API, mixed precision (FP16 input, FP32 accumulate), TFLOPS |
| Four MMAs per warp | `../06-tensorcore/mma_m8n8k4_four.cu` | Lane fragments for four independent `m8n8k4` FP16 MMA operations |
| CUTLASS | `02-cutlass-intro/cutlass_demo.cu` | Template abstractions for GEMM, memory hierarchy operators |
| CuTe fragments | `02-cutlass-intro/make_fragment_like.cu` | Compact per-thread register tensors with `make_fragment_like` |
| CuTe MMA atom | `02-cutlass-intro/mma_atom_demo.cu` | One-warp SM80 `MMA_Atom`, fragment partitioning, and validation |
| FlashAttention | `03-flash-attention/flash_attention_stub.cu` | Fused attention, tiled softmax, IO-aware computation |

**Exercise**: Run `tensor_core_wmma.cu` and compare FP32 vs Tensor Core TFLOPS. How close does each get to theoretical peak?

## Common Performance Metrics

| Metric | How to Measure | Target |
|--------|---------------|--------|
| Effective Bandwidth | `bytes / time` | >80% of theoretical peak |
| Achieved FLOP/s | `operations / time` | >60% of theoretical peak |
| Occupancy | `active warps / max warps` | >50% (often not the bottleneck) |
| L1 Hit Rate | `ncu --metrics l1tex__t_sector_hit_rate` | >75% |
| L2 Hit Rate | `ncu --metrics lts__t_sector_hit_rate` | >50% |
| Branch Efficiency | `ncu --metrics smsp__branch_efficiency` | >95% |
| Sectors/Request | `ncu --metrics l1tex__t_sectors_pipe_lsu` | >6 (of 8) for coalescing |

## Roofline Analysis

The roofline model plots **arithmetic intensity** (FLOPs/byte) vs **performance** (FLOPs/s):

```
Performance ▲
(FLOPs/s)   │  ┌──── Compute Bound ────┐
            │  │                        │
   Peak     │──┤   ▲                    │
   FLOP/s   │  │   │                    │
            │  │   │                    │
            │  │   │                    │
            │  │   │                    │
   Peak     │  │   │   Memory Bound     │
   BW       │──┤   │                    │
            │  │   │                    │
            │  └───┴────────────────────►
                   ▲    Arithmetic
                   │    Intensity
               Ridge Point          (FLOPs/byte)
```

- Left of ridge = **memory bound** (optimize data movement)
- Right of ridge = **compute bound** (optimize computation)

Use Nsight Compute: look for "Speed Of Light" → "Roofline" chart.

## Project Structure

```
cuda-tutorial/
├── Makefile                    # Build all targets, profile, run
├── common/
│   ├── helpers.h               # CUDA_CHECK, device info, grid math
│   └── timing.h                # CpuTimer, GpuTimer (cudaEvents)
├── 01-introduction/
│   ├── 00-hello-world/
│   ├── 01-vector-add/
│   └── 02-matrix-multiply-naive/
├── 02-profiling-basics/
│   ├── 01-nsight-systems/
│   ├── 02-nsight-compute/
│   └── 03-bottleneck-analysis/
├── 03-memory-hierarchy/
│   ├── 01-global-memory/
│   ├── 02-shared-memory/
│   ├── 03-coalesced-access/
│   ├── 04-bank-conflicts/
│   └── 05-register-pressure/
├── 04-optimization-techniques/
│   ├── 01-occupancy/
│   ├── 02-warp-divergence/
│   ├── 03-streams/
│   ├── 04-atomics/
│   └── 05-tiled-matrix-multiply/
├── 05-advanced/
│   ├── 01-tensor-cores/
│   ├── 02-cutlass-intro/
│   └── 03-flash-attention/
├── scripts/
│   ├── profile_nsys.sh         # Batch Nsight Systems profiling
│   ├── profile_ncu.sh          # Nsight Compute profiling
│   └── run_benchmarks.sh       # Run all benchmarks
└── README.md
```

## Recommended Study Path

### Week 1-2: Foundation + Profiling
1. Run `hello_world.cu` — understand the grid/block/thread model
2. Run `print_device_info()` — understand your GPU's capabilities
3. Run `vector_add.cu` with all 3 variants — learn bandwidth measurement
4. Profile with `nsys` and `ncu` — get comfortable with the tools
5. Run `bottleneck.cu` — learn to identify kernel types from profiler output

### Week 3-4: Memory Hierarchy
1. Work through all 5 memory examples in order
2. For each: run, then profile with `ncu --set full`
3. Plot bandwidth vs stride for global memory
4. Understand the shared memory vs L1 cache tradeoff
5. Check register usage with `--ptxas-options=-v`

### Week 5-6: Optimization
1. Tune occupancy for your specific GPU
2. Measure warp divergence impact
3. Implement stream concurrency
4. Optimize atomics for your access pattern
5. Compare tiled vs naive matmul — the classic optimization case study

### Week 7-8: Advanced
1. Enable Tensor Cores with WMMA
2. Install CUTLASS and try a few GEMM configurations
3. Study the FlashAttention algorithm
4. Profile everything and compile a performance report

## Debugging and Analysis Tips

### Compile-time checks
```bash
# Check register usage and shared memory
nvcc --ptxas-options=-v kernel.cu

# Generate PTX assembly
nvcc --ptx kernel.cu

# Generate cubin (binary)
nvcc --cubin kernel.cu
```

### Runtime checks
```bash
# Enable CUDA validation
export CUDA_LAUNCH_BLOCKING=1

# Enable sync checker (for invalid sync)
export CUDA_SYNC_CHECK=1

# Enable compute sanitizer (memory errors)
compute-sanitizer ./bin/<target>
```

## References

- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [Nsight Systems Documentation](https://docs.nvidia.com/nsight-systems/)
- [Nsight Compute Documentation](https://docs.nvidia.com/nsight-compute/)
- [CUTLASS](https://github.com/NVIDIA/cutlass)
- [FlashAttention](https://github.com/HazyResearch/flash-attention)
- [CUDA Mode (Youtube)](https://www.youtube.com/@CUDAMODE)
