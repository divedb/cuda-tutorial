# PTX cache operators

This example issues explicit `ld.global.ca`, `ld.global.cg`, and
`ld.global.cs` instructions and compares them on a repeatedly accessed working
set.

Build and run:

```bash
make 03-memory-hierarchy/06-cache-operators/cache_operators
./bin/03-memory-hierarchy/06-cache-operators/cache_operators

# working-set KiB and repeat count are optional
./bin/03-memory-hierarchy/06-cache-operators/cache_operators 32 2000
./bin/03-memory-hierarchy/06-cache-operators/cache_operators 4096 100
```

Confirm that the inline assembly survived compilation:

```bash
nvcc -O3 -arch=sm_80 -std=c++17 -Icommon --ptx \
  03-memory-hierarchy/06-cache-operators/cache_operators.cu \
  -o /tmp/cache_operators.ptx
grep -E 'ld\.global\.(ca|cg|cs)' /tmp/cache_operators.ptx
```

Profile the three template-generated kernels separately with Nsight Compute:

```bash
ncu --kernel-name-base demangled \
  --metrics l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum,\
lts__t_sectors_op_read_lookup_hit.sum,lts__t_sectors_op_read.sum \
  ./bin/03-memory-hierarchy/06-cache-operators/cache_operators 128 1000
```

Interpretation:

- `.ca` caches at all levels and is the default load policy.
- `.cg` bypasses L1 and caches at L2, which can avoid L1 pollution.
- `.cs` uses an evict-first policy for streaming data.
- `.lu` means last use; on global addresses it behaves like `.cs`.
- `.cv` invalidates a matching L2 line and refetches when used on a global
  System Memory address. It is not a useful device-memory benchmark here.
- Store operators are `.wb` (default), `.cg`, `.cs`, and `.wt`.

Cache operators are performance hints, not synchronization or memory-ordering
operations. Results differ with GPU architecture, cache configuration, working
set, and other traffic. Use the profiler counters—not timing alone—to establish
what happened on a particular GPU.
