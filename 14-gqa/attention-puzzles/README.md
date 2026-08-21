# Attention puzzle sources

These are intentionally incomplete source-level exercises corresponding to
stages A1–A9 in `../GQA_OPTIMIZATION_CHALLENGE.md`. They are excluded from the
top-level Makefile so blanks cannot break `make 14-gqa`.

For each stage:

1. Copy the previous completed implementation to the suggested target in the
   progression document.
2. Copy the kernel/API fragment from the matching puzzle file into it.
3. Replace every `_____` and complete every `PUZZLE` block.
4. Add the resulting `.cu` file directly under `14-gqa/`; it will then be
   discovered automatically by the Makefile.
5. Run the awkward-shape tests before profiling.

Puzzle dependencies are sequential. A2 assumes a working A1, and so on. The
files focus on the new concept at each stage rather than repeating allocation,
CLI parsing, reference attention, and error reporting from
`../gqa_v3_gemm_attention.cu`.
