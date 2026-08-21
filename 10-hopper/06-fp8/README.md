# FP8 formats

Hopper Tensor Cores add native FP8 matrix operations. CUDA exposes the two
standard encodings in `cuda_fp8.h`:

- E4M3: four exponent bits and three mantissa bits; more precision, less range
- E5M2: five exponent bits and two mantissa bits; more range, less precision

The demo converts representative FP32 values to both one-byte formats on the
GPU and back to FP32 for display. The different rounding is deliberately
visible. This isolates representation and conversion; the WGMMA demo isolates
the Tensor Core execution protocol.

```bash
make 10-hopper/06-fp8/fp8
./bin/10-hopper/06-fp8/fp8
```

The final line reports both type sizes and `PASSED`. Real FP8 training or
inference also needs explicit scaling because FP8's dynamic range is small.
E4M3 and E5M2 selection is workload-dependent, and accumulation is normally
performed in FP16 or FP32.
