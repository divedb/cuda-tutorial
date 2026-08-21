# DPX instructions

DPX is Hopper's accelerated instruction family for the integer min/max and
add-min/add-max recurrences common in dynamic programming: Smith-Waterman,
Needleman-Wunsch, Floyd-Warshall, and similar algorithms.

This demo isolates two PTX operations:

- `viaddmax.s32`: `max(a + b, c)` in one instruction
- `vimin3.s32`: `min(a, b, c)` in one instruction

The GPU results are compared element-by-element with ordinary C++ expressions.

```bash
make 10-hopper/05-dpx/dpx
./bin/10-hopper/05-dpx/dpx
```

Expected output: `DPX viaddmax + vimin3: PASSED`.

This is a semantic demo, not a claim that replacing isolated scalar operations
automatically accelerates an application. A full wavefront algorithm must also
manage dependency order and memory traffic. Use `cuobjdump --dump-sass` or
Nsight Compute on the H100 to confirm and count generated DPX instructions.
