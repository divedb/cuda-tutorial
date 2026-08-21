# Tensor Memory Accelerator (TMA)

Hopper's TMA moves multidimensional tensor tiles between global and shared
memory. A single thread supplies a 128-byte tensor-map descriptor and tile
coordinates; hardware performs address generation, bounds handling, and the
asynchronous transfer. This frees the other threads and their registers for
compute.

The host encodes a 32x32 row-major matrix with `cuTensorMapEncodeTiled`. Each
CTA issues one 8x16 `cp.async.bulk.tensor.2d` transfer, waits on an SM90
transaction barrier (`mbarrier`), adds one, and stores the tile normally.

```bash
make 10-hopper/03-tma-copy/tma_copy
./bin/10-hopper/03-tma-copy/tma_copy
```

Expected output: `TMA 2-D tiled copy: PASSED`.

Tensor maps require an aligned global base address (satisfied by `cudaMalloc`),
legal strides, and tile dimensions supported by the selected swizzle. The
descriptor is passed as `__grid_constant__` so CUDA does not make a per-thread
local copy. Production kernels normally double-buffer several TMA stages and
overlap them with WGMMA.
