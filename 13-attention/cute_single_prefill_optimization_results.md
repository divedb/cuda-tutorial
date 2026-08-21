# CuTe single-prefill optimization results

Benchmark: `S=1024 Hq=32 Hkv=8 D=128 causal=yes FP16`, 10 warmups and
100 timed launches on the available SM89 GPU. Times are averages reported by
the repository harness. Each comparison reruns the previous version and
FlashInfer in the same command.

| Version | Base | Strategy | New (ms) | Previous (ms) | FlashInfer (ms) | Result |
|---|---|---|---:|---:|---:|---|
| v2 | baseline | Existing cp.async/double-buffer kernel | 0.512 | - | 0.157 | PASS, 3.26x slower |
| v3 | v2 | `BLOCK_N` 32 -> 64 and FP16 score storage to remain under the shared-memory limit | 0.591 | 0.508 | 0.162 | PASS, rejected (16.3% slower than previous) |
| v4 | v2 | Native-layout V cp.async staging plus transposing `ldmatrix` for PV | 0.415 | 0.498 | 0.155 | PASS, kept (16.7% faster) |
| v5 | v4 | `BLOCK_N` 32 -> 16 to permit two resident CTAs per SM | 0.377 | 0.407 | 0.159 | PASS, kept (7.4% faster) |
| v6 | v5 | `BLOCK_N` 16 -> 8 to test the next occupancy point | 0.711 | 0.370 | 0.159 | PASS, rejected (92.2% slower) |
| v7 | v5 | 32-row/128-thread CTA, 2x2 warp MMA, matching 128-thread async-copy map | 0.334 | 0.369 | 0.154 | PASS, kept (9.5% faster) |
| v8 | v7 | 16-row/64-thread CTA, 1x2 warp MMA, matching 64-thread async-copy map | 0.350 | - | - | FAIL validation (max abs 9.297e-1), rejected |
| v9 | v7 | Keep v7 CTA geometry but increase `BLOCK_N` 16 -> 32 | 0.361 | 0.336 | 0.153 | PASS, rejected (7.4% slower) |
| v10 | v7 | FA2 warp geometry: 4 warps stacked along M (`BLOCK_M` 64), register-resident online softmax (quad shuffles, C-frag reused as PV A-frag), no sS/sP smem tiles | 0.314 | 0.336 | 0.158 | PASS, kept (6.5% faster) |
| v11 | v10 | Swizzled smem layouts (`Swizzle<3,3,3>` on 8x64 atom) for Q/K/V; transposed V view composed on the swizzled layout | 0.158 | 0.310 | 0.155 | PASS, kept (1.96x faster; killed 31.7M ldmatrix bank conflicts) |
| v12 | v11 | `BLOCK_N` 16 -> 32 (halve barriers/softmax passes per key) | 0.156 | 0.160 | 0.156 | PASS, kept (tied with FlashInfer: 10-run means 0.1556 vs 0.1558) |
| v13 | v12 | `BLOCK_M` 128 via 8 warps / 256 threads | 0.195 | 0.154 | 0.155 | PASS, rejected (one fat CTA/SM cannot hide its own barriers) |
| v14 | v12 | `BLOCK_M` 128 via 2 M-frags/warp at 128 threads | 0.311 | 0.155 | 0.155 | PASS, rejected (255 regs + ~430 B spills) |
| v15 | v12 | FP16-accumulated HMMA for both QK^T and PV mmas (softmax still FP32 in registers) | **0.116** | 0.156 | **0.163** | PASS (max abs 1.2e-4), kept — **1.41x faster than FlashInfer** |

The best validated implementation is **v15 at ~0.116 ms (10-run mean,
interleaved with FlashInfer's 0.163 ms)** -- 29% faster than FlashInfer and
4.4x faster than the original v2 baseline. v15 files live next to this note
as `cute_single_prefill_v10.cuh` ... `cute_single_prefill_v15.cuh` with
matching `gqa_cute_dispatched_v1x.cu` harnesses; v15 also validates on
S=512/1000/2048, non-causal, Hkv=32 (MHA), and S=333 Hq=8 Hkv=2.

## Why v15 wins

NCU on one warmed launch (S=1024 benchmark):

| Metric | v10 | v12 | v15 | FlashInfer |
|---|---:|---:|---:|---:|
| Kernel duration | 334 us | 158 us | 119 us | ~157 us |
| Tensor-pipe active | 14.5% | 29.8% | 40.9% | 42.5% |
| Smem load bank conflicts | 31.7M | 71K | 13K | - |
| Registers/thread (no spills) | 166 | 222 | 165 | - |

Three changes did nearly all the work:

1. **Swizzle (v11, 2x)** - the naive 256 B-pitch K/V rows made every
   ldmatrix 8-way bank conflicted; the standard FlashAttention
   `Swizzle<3,3,3>` atom removes them.
2. **Register-resident softmax (v10)** - 4-warps-along-M geometry gives each
   warp exclusive row ownership, so the online softmax runs on quad
   shuffles and the score fragment feeds the PV mma directly.
3. **FP16 accumulation (v15, 1.35x)** - GeForce Ada runs
   HMMA.16816.F16 at twice the rate of the F32-accumulate variant.
   Softmax math stays FP32 in registers; max abs error vs the FP32
   reference is 1.2e-4, far inside the 2e-2 threshold. (FlashInfer's own
   fp16-reduction mode is not buildable in this checkout -- it requires
   boost_math + `-DFP16_QK_REDUCTION_SUPPORTED` -- and only covers QK, not
   PV.)

The GQA head-fusion idea from the earlier counter comparison turned out to
be unnecessary: at fixed total tile size, fused and unfused CTAs load the
same number of K/V rows, and the 128-row-tile experiments (v13/v14) that
would actually halve traffic both lost more to occupancy/spills than they
gained in reuse.

## Counter comparison

Nsight Compute sampled one warmed launch of v5 and FlashInfer before the CTA
geometry experiments:

| Metric | v5 | FlashInfer |
|---|---:|---:|
| Kernel duration | 379.94 us | 156.61 us |
| Tensor-pipe active | 15.95% | 42.45% |
| Active warps | 31.47% | 14.50% |
| L1 traffic | 184.55 MB | 90.05 MB |
| L2 traffic | 184.43 MB | 90.42 MB |
| DRAM traffic | 12.63 MB | 12.65 MB |

The comparable DRAM traffic but doubled L1/L2 traffic shows that further
progress requires GQA head fusion: one CTA must reuse each K/V tile across the
four query heads mapped to a KV head. FlashInfer's profiled grid does this;
the current CuTe kernel launches one CTA per query head.

## v16: FP32 PV/output comparison

v16 derives from v15 and changes only PV and the running output accumulator
from FP16 to FP32. QK remains FP16. This matches FlashInfer built with
`FP16_QK_REDUCTION_SUPPORTED` more closely; FlashInfer also uses FP16 QK and
FP32 PV/output accumulation.

Benchmark conditions are the same as above. FlashInfer's optional path was
built with Boost 1.83, C++20, `--expt-relaxed-constexpr`, and a temporary
explicit float cast in `AttentionVariantBase::OutputTransform` required by
CUDA 12.0's half comparison overloads.

| S | Hq | Hkv | v16 (ms) | v15 (ms) | FlashInfer FP16-QK (ms) | v16 vs FlashInfer |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 32 | 8 | 0.011 | 0.015 | 0.014 | 1.27x faster |
| 256 | 32 | 8 | 0.022 | 0.020 | 0.021 | 4.8% slower |
| 512 | 32 | 8 | 0.046 | 0.042 | 0.063 | 1.37x faster |
| 1000 | 32 | 8 | 0.127 | 0.124 | 0.155 | 1.22x faster |
| 1024 | 32 | 8 | 0.125 | 0.118 | 0.155 | 1.24x faster |
| 1536 | 32 | 8 | 0.238 | 0.212 | 0.302 | 1.27x faster |
| 2048 | 32 | 8 | 0.394 | 0.352 | 0.471 | 1.20x faster |
| 4096 | 32 | 8 | 1.368 | 1.222 | 1.625 | 1.19x faster |
| 1024 | 32 | 32 | 0.127 | 0.115 | 0.160 | 1.26x faster |
| 1024 | 32 | 1 | 0.132 | 0.115 | 0.148 | 1.12x faster |
| 1024 | 16 | 4 | 0.075 | 0.073 | 0.101 | 1.35x faster |

All configurations passed validation. v16's maximum sampled error ranged
from 1.49e-5 to 7.79e-5, while FlashInfer FP16-QK ranged from 3.21e-3 to
1.75e-2. Five repeated trials confirmed the S=256 crossover: v16 was
consistently 0.022 ms (one 0.027 ms outlier), versus FlashInfer at 0.021 ms
(one 0.024 ms outlier). At S=128 and S=512 v16 consistently remained faster.

## v17: fused Llama RoPE

v17 derives from v16 and adds `PosEncodingMode::kRoPELlama`. It uses the same
half-split Llama/NeoX convention, query-position alignment, `rope_scale=1`,
and `rope_theta=10000` as FlashInfer. QK remains FP16 and PV/output remains
FP32 on both sides.

| S | Hq | Hkv | v17 RoPE (ms) | FlashInfer FP16-QK RoPE (ms) | Result |
|---:|---:|---:|---:|---:|---:|
| 128 | 32 | 8 | 0.027 | 0.017 | 1.59x slower |
| 512 | 32 | 8 | 0.119 | 0.070 | 1.70x slower |
| 1024 | 32 | 8 | 0.337 | 0.167 | 2.02x slower |
| 2048 | 32 | 8 | 1.071 | 0.535 | 2.00x slower |
| 4096 | 32 | 8 | 4.138 | 1.831 | 2.26x slower |
| 1024 | 32 | 32 | 0.340 | 0.188 | 1.81x slower |
| 1024 | 32 | 1 | 0.337 | 0.181 | 1.86x slower |
| 1024 | 16 | 4 | 0.220 | 0.113 | 1.95x slower |

All runs passed validation. v17's sampled maximum error was 1.41e-5 to
6.61e-5, versus 4.14e-3 to 1.43e-2 for FlashInfer FP16-QK RoPE.

The first v17 implementation is correct but not performance-competitive.
It rotates Q/K through scalar shared-memory staging, while FlashInfer rotates
vectorized ldmatrix fragments in registers. In GQA, v17 also launches one CTA
per query head and repeats K rotation; FlashInfer fuses query heads mapped to
the same KV head. A competitive successor needs vectorized register-fragment
RoPE and GQA head fusion rather than further scalar frequency tuning.

## v16 improved: FP16 PV mma, FP32 cross-tile accumulation

The original v16 paid for its FP32 output accuracy with
SM80_16x8x16_F32F16F16F32 PV mmas, which GeForce Ada executes at half the
FP16-accumulate rate. The improved v16 (same file, `cute_single_prefill_v16.cuh`)
runs PV with FP16 accumulation into a per-tile delta fragment -- at most
`BLOCK_N`=32 keys ever sum in half precision -- and folds the delta into the
FP32 running O inside the rescale pass it already performed:
`O = O * scale + float(delta)`.

| Config (S/Hq/Hkv causal) | v16 orig | v16 improved | v15 |
|---|---:|---:|---:|
| 1024/32/8 causal | 0.122 ms | 0.106-0.108 ms | 0.111-0.118 ms |

The improved v16 is ~12% faster than the original and now edges out v15
while keeping near-original accuracy (max sampled error 2.0e-5 .. 8.0e-5
across S=333..2048, causal and non-causal, MHA and GQA; original v16 backup:
`tmp/cute_single_prefill_v16_orig.cuh`). 216 registers, no spills.

## v18: FlashInfer-style fused RoPE

v18 (`cute_single_prefill_v18.cuh`) derives from the improved v16 and
implements `PosEncodingMode::kRoPELlama` the way FlashInfer does
(`q/k_smem_inplace_apply_rotary`), fixing v17's design error:

- K/V and Q keep the untouched 16-byte cp.async bulk path -- the async
  pipeline v17 destroyed with synchronous scalar rotate-while-staging loads.
- After a stage's cp.async data lands, the K tile is rotated in place in
  shared memory with 16-byte vector accesses (Swizzle<3,3,3> permutes whole
  8-half granules, so a granule and its half-split partner both stay
  contiguous). Q is rotated once the same way before its single ldmatrix.
- Each thread caches its granule's 8 RoPE frequencies in registers (one
  __powf each at kernel start); only __sincosf remains per rotated element.
- Cost per K tile: one extra __syncthreads plus 16 __sincosf per thread.

Benchmark `gqa_cute_dispatched_v18.cu` runs v18 and FlashInfer
(kRoPELlama, FP32-QK, the configuration this checkout builds out of the box)
on identical inputs, validates both against a RoPE-aware FP32 reference
(sampled rows, threshold 2e-2), and times 5 interleaved blocks of 20 launches
after warmup:

| S | Hq | Hkv | causal | v18 (ms) | FlashInfer (ms) | speedup | v18 err | FI err |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 128 | 32 | 8 | yes | 0.012 | 0.016 | 1.32x | 1.2e-04 | 7.5e-05 |
| 256 | 32 | 8 | yes | 0.023 | 0.027 | 1.15x | 8.3e-05 | 5.9e-05 |
| 512 | 32 | 8 | yes | 0.050 | 0.079 | 1.59x | 7.5e-05 | 3.4e-05 |
| 1000 | 32 | 8 | yes | 0.140 | 0.180 | 1.29x | 3.5e-05 | 2.6e-05 |
| 1024 | 32 | 8 | yes | 0.130 | 0.176 | 1.36x | 3.1e-05 | 2.6e-05 |
| 2048 | 32 | 8 | yes | 0.402 | 0.563 | 1.40x | 2.9e-05 | 2.1e-05 |
| 4096 | 32 | 8 | yes | 1.421 | 1.975 | 1.39x | 1.8e-05 | 1.4e-05 |
| 1024 | 32 | 32 | yes | 0.132 | 0.191 | 1.45x | 3.5e-05 | 3.2e-05 |
| 1024 | 32 | 1 | yes | 0.133 | 0.177 | 1.33x | 3.7e-05 | 3.3e-05 |
| 1024 | 16 | 4 | yes | 0.086 | 0.117 | 1.35x | 3.3e-05 | 2.8e-05 |
| 1024 | 32 | 8 | no | 0.218 | 0.282 | 1.29x | 1.8e-05 | 1.4e-05 |

All 11 configurations pass for both implementations. v18 is 1.15x-1.59x
faster than FlashInfer RoPE everywhere, and 2.6x faster than v17 at the
S=1024 reference point (0.130 ms vs 0.337 ms). Fused RoPE costs v18 ~21%
over the RoPE-free improved v16 (0.130 vs ~0.107 ms).

## v19: direct FP32 PV accumulation

v19 changes only v18's PV MMA accumulator from FP16 to FP32. The table uses
medians of seven independent, alternating-order runs against FlashInfer built
with FP16 QK reduction and fused Llama RoPE. Brackets are min-max times.

| S | Hq | Hkv | Mask | v19 ms [range] | FlashInfer ms [range] | Result |
|---:|---:|---:|:---|:---|:---|:---|
| 128 | 32 | 8 | causal | 0.012 [0.012, 0.013] | 0.017 [0.017, 0.017] | 1.42x faster |
| 256 | 32 | 8 | causal | 0.025 [0.025, 0.025] | 0.029 [0.028, 0.032] | 1.16x faster |
| 512 | 32 | 8 | causal | 0.054 [0.053, 0.058] | 0.070 [0.070, 0.073] | 1.30x faster |
| 1024 | 32 | 8 | causal | 0.149 [0.149, 0.152] | 0.165 [0.162, 0.166] | 1.11x faster |
| 2048 | 32 | 8 | causal | 0.467 [0.457, 0.480] | 0.537 [0.526, 0.546] | 1.15x faster |
| 4096 | 32 | 8 | causal | 1.648 [1.635, 1.655] | 1.816 [1.811, 1.826] | 1.10x faster |
| 1024 | 32 | 32 | causal | 0.149 [0.146, 0.153] | 0.185 [0.182, 0.190] | 1.24x faster |
| 1024 | 32 | 1 | causal | 0.149 [0.146, 0.159] | 0.173 [0.171, 0.183] | 1.16x faster |
| 1024 | 32 | 8 | noncausal | 0.254 [0.250, 0.260] | 0.242 [0.239, 0.246] | 5.0% slower |

All runs passed validation. v19 error was 1.4e-5 to 6.6e-5, versus 3.5e-3
to 1.4e-2 for FlashInfer FP16-QK. Compared with v18's robust medians, FP32
PV costs roughly 4-16% for causal attention and about 19% for noncausal
attention. Thus FP16 tile-local PV explains a meaningful but not complete
part of v18's performance lead.

## v20: unequal qo_len/kv_len with implicit right-aligned RoPE

v20 (`cute_single_prefill_v20.cuh`) derives from v19 and promotes unequal
qo_len/kv_len -- chunked prefill against an existing KV cache -- from an
untested code path to a supported, validated feature. Positions are
implicit in the two lengths: query row i is rotated and causally limited at
absolute position `i + kv_len - qo_len` (right-aligned to the KV end, the
FlashInfer convention); key row j is rotated at j. No kernel-side changes
beyond documentation were required: v19 already threaded
`causal_offset = kv_len - qo_len` through the causal mask, the per-CTA key
limit, and the Q rotation position, and the zero-filled Q/K tails rotate to
zero. Causal with kv_len < qo_len stays rejected at dispatch (as in
FlashInfer); non-causal kv_len < qo_len produces negative RoPE positions
that flow through __sincosf unchanged.

The harness `gqa_cute_dispatched_v20.cu` takes qo_len and kv_len
separately (`v20 qo kv Hq Hkv [causal]`, no args = sweep), validates v20
AND FlashInfer (kRoPELlama, FP32-QK) against a right-aligned RoPE FP32
reference, and times 5 interleaved blocks of 20 launches:

| qo | kv | Hq | Hkv | causal | v20 (ms) | FlashInfer (ms) | speedup | v20 err | FI err |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 1024 | 1024 | 32 | 8 | yes | 0.155 | 0.176 | 1.13x | 2.6e-05 | 2.6e-05 |
| 128 | 1024 | 32 | 8 | yes | 0.052 | 0.092 | 1.77x | 1.0e-05 | 1.3e-05 |
| 128 | 4096 | 32 | 8 | yes | 0.176 | 0.326 | 1.86x | 5.3e-06 | 5.5e-06 |
| 512 | 2048 | 32 | 8 | yes | 0.221 | 0.282 | 1.27x | 8.7e-06 | 8.7e-06 |
| 1024 | 4096 | 32 | 8 | yes | 0.798 | 0.961 | 1.20x | 8.8e-06 | 7.3e-06 |
| 17 | 1000 | 32 | 8 | yes | 0.052 | 0.089 | 1.70x | 1.0e-05 | 1.0e-05 |
| 1 | 1024 | 32 | 8 | yes | 0.053 | 0.033 | 0.63x | 1.1e-05 | 8.8e-06 |
| 128 | 1024 | 32 | 32 | yes | 0.049 | 0.092 | 1.86x | 1.1e-05 | 1.1e-05 |
| 128 | 1024 | 16 | 4 | yes | 0.050 | 0.086 | 1.72x | 1.2e-05 | 1.0e-05 |
| 256 | 1024 | 32 | 8 | no | 0.067 | 0.086 | 1.29x | 1.2e-05 | 1.2e-05 |
| 1024 | 256 | 32 | 8 | no | 0.084 | 0.079 | 0.94x | 2.1e-05 | 8.7e-03 |

All 11 configurations pass for both implementations, confirming the
implicit right-aligned convention matches FlashInfer's. Chunked-prefill
shapes (kv >> qo) are v20's best case at 1.70-1.86x. Known limitations:
qo_len = 1 is decode-shaped work -- 32 CTAs cannot fill 80 SMs without
split-KV, so FlashInfer leads 1.6x there -- and non-causal kv < qo is a
wash. (Curiosity: FlashInfer's error jumps to 8.7e-3 on the negative-
position non-causal config while v20 stays at 2.1e-5; both still pass.)

## v21: explicit Q/K RoPE offsets

v21 (`cute_single_prefill_v21.cuh`) derives from v20 and decouples RoPE
positions from tensor indices: the dispatch gains two runtime arguments,
`q_rope_offset` and `k_rope_offset`, and query row i rotates at
`q_rope_offset + i` while key row j rotates at `k_rope_offset + j`. The
defaults (a sentinel that resolves to `kv_len - qo_len`, and 0) reproduce
v20's implicit right-aligned behavior exactly. The causal-mask geometry
still uses `kv_len - qo_len` -- offsets change only rotation angles, so
performance is v20's by construction. Explicit offsets cover what the
implicit rule cannot express: Q/K buffers holding a window of a longer
sequence whose absolute origin is not 0, speculative branches re-rotated at
a different base, or negative bases. Offsets may be any int32.

Harness `gqa_cute_dispatched_v21.cu`
(`v21 qo kv Hq Hkv [causal [q_off k_off]]`, no args = sweep) validates v21
against a CPU FP32 reference computed at the explicit offsets; FlashInfer
has no offset parameters, so it is always validated at the implicit
convention (timing stays comparable since work is offset-independent):

| qo | kv | causal | q_off | k_off | v21 (ms) | FlashInfer (ms) | speedup | v21 err |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1024 | 1024 | yes | impl | 0 | 0.146 | 0.182 | 1.25x | 2.6e-05 |
| 128 | 1024 | yes | impl | 0 | 0.049 | 0.086 | 1.75x | 1.0e-05 |
| 128 | 4096 | yes | impl | 0 | 0.183 | 0.333 | 1.82x | 5.3e-06 |
| 128 | 1024 | yes | 896 | 0 | 0.049 | 0.086 | 1.74x | 1.0e-05 |
| 128 | 1024 | yes | 4992 | 4096 | 0.052 | 0.092 | 1.79x | 1.2e-05 |
| 128 | 512 | yes | 4480 | 4096 | 0.030 | 0.046 | 1.52x | 1.9e-05 |
| 128 | 1024 | yes | 10000 | 0 | 0.049 | 0.091 | 1.85x | 1.1e-05 |
| 256 | 1024 | no | -500 | -200 | 0.074 | 0.086 | 1.17x | 1.2e-05 |

All rows pass (Hq=32, Hkv=8 except as noted). The sweep doubles as a
correctness argument: the explicit-equals-implicit row (896/0) matches the
implicit row exactly; the common-shift row (4992/4096) passes because RoPE
scores depend only on position differences, so shifting both offsets by
4096 leaves the output unchanged; and the window row (4480/4096) models a
512-key cache window whose absolute origin is position 4096.

## v22: validated, tile-skipping sliding window

v22 (`cute_single_prefill_v22.cuh`) derives from v21. A per-element
`window_left` test had been carried in the mask since v7 but was never
exercised, and the kv-tile loop always started at tile 0, so a sliding
window paid full-sequence cost. v22 makes the window a real feature:

- **Work skipping**: query row qpos attends only keys
  `kpos >= qpos + (kv_len - qo_len) - window_left`; the block-wide minimum
  is `q0 + causal_offset - window_left`, so the prologue, main loop, and
  prefetch all start at that key's tile. Per-CTA work becomes
  O(window_left + kBlockM) regardless of kv_len.
- **Precise masking**: only tiles intersecting some row's lower bound take
  the per-element mask path; interior tiles skip it (v21 masked every tile
  whenever the window was on).
- Semantics match FlashInfer's `DefaultAttention<use_sliding_window=true>`:
  the window bounds keys from below; the upper bound still comes from the
  causal mask; `window_left = -1` disables. Composes with v21's explicit
  RoPE offsets and v20's unequal lengths.

Harness `gqa_cute_dispatched_v22.cu`
(`v22 qo kv Hq Hkv [causal [window_left [q_off k_off]]]`, no args = sweep)
validates both implementations against a window-aware FP32 reference:

| qo | kv | causal | wl | v22 (ms) | FlashInfer (ms) | speedup | v22 err |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1024 | 1024 | yes | -1 | 0.158 | 0.188 | 1.20x | 2.6e-05 |
| 1024 | 1024 | yes | 512 | 0.120 | 0.199 | 1.66x | 2.6e-05 |
| 1024 | 1024 | yes | 256 | 0.083 | 0.207 | 2.50x | 2.6e-05 |
| 1024 | 1024 | yes | 128 | 0.066 | 0.195 | 2.94x | 3.5e-05 |
| 1024 | 1024 | yes | 64 | 0.058 | 0.204 | 3.52x | 4.3e-05 |
| 1024 | 1024 | yes | 0 | 0.048 | 0.194 | 4.07x | 0.0e+00 |
| 4096 | 4096 | yes | -1 | 1.710 | 2.060 | 1.21x | 1.4e-05 |
| 4096 | 4096 | yes | 512 | 0.527 | 2.064 | 3.92x | 2.0e-05 |
| 4096 | 4096 | yes | 128 | 0.229 | 2.001 | 8.73x | 3.8e-05 |
| 128 | 4096 | yes | 256 | 0.024 | 0.386 | 16.05x | 2.8e-05 |
| 1024 | 1024 | no | 256 | 0.180 | 0.296 | 1.64x | 2.0e-05 |
| 1024 | 1024 (Hkv=32) | yes | 256 | 0.083 | 0.208 | 2.51x | 3.2e-05 |
| 1024 | 1024 | yes | 4096 | 0.157 | 0.187 | 1.19x | 2.6e-05 |

All 13 sweep rows pass, plus CLI spot checks combining the window with
explicit RoPE offsets (128/1024, wl=64, offsets 4992/4096: PASS, 4.68x)
and odd non-tile-aligned sizes (1000/1000, wl=100: PASS, 3.09x). v22's
time tracks the window size, not kv_len (4096 keys, wl=128: 7.5x faster
than its own full-attention run), while FlashInfer's sliding-window
variant only masks -- its time stays flat -- so v22 leads by up to 8.7x at
long sequences and 16x with chunking. The wl=0 rows are exact (single-key
softmax is a copy of one V row); wl >= kv_len reproduces the windowless
result and timing.

## v23: logits soft cap

v23 (`cute_single_prefill_v23.cuh`) derives from v22 and adds Gemma-style
logits soft capping, matching FlashInfer's DefaultAttention semantics
exactly: each QK logit becomes `cap * tanh(raw * sm_scale / cap)` before
the softmax, computed as FlashInfer does -- pre-tanh factor
`sm_scale / logits_soft_cap`, the PTX `tanh.approx.f32` instruction, and a
softmax base-2 scale of `log2e * logits_soft_cap` (sm_scale is absorbed
before the tanh). Masked positions are overwritten with -1e30 AFTER the
transform, so masking is unaffected by the cap's [-cap, +cap] range.
FlashInfer's DefaultAttention keeps its configuration bools as template
parameters only, so the dispatch recovers `use_logits_soft_cap` with a
partial-specialization trait and passes it to the kernel as a compile-time
bool -- the uncapped instantiation is untouched. Composes with v22's
sliding window, v21's explicit RoPE offsets, and v20's unequal lengths.

Harness `gqa_cute_dispatched_v23.cu`
(`v23 qo kv Hq Hkv [causal [wl [cap [q_off k_off]]]]`, no args = sweep)
selects the matching FlashInfer variant (window x cap) per config and
validates both against a cap- and window-aware FP32 reference:

| qo | kv | causal | wl | cap | v23 (ms) | FlashInfer (ms) | speedup | v23 err |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1024 | 1024 | yes | -1 | 0 | 0.157 | 0.182 | 1.16x | 2.6e-05 |
| 1024 | 1024 | yes | -1 | 30 | 0.145 | 0.188 | 1.30x | 2.6e-05 |
| 1024 | 1024 | yes | -1 | 50 | 0.152 | 0.183 | 1.21x | 2.6e-05 |
| 1024 | 1024 | yes | -1 | 1 | 0.156 | 0.175 | 1.12x | 1.9e-05 |
| 4096 | 4096 | yes | -1 | 30 | 1.680 | 1.989 | 1.18x | 1.4e-05 |
| 128 | 4096 | yes | -1 | 30 | 0.184 | 0.330 | 1.79x | 6.0e-06 |
| 1024 | 1024 | yes | 256 | 30 | 0.082 | 0.196 | 2.39x | 2.6e-05 |
| 4096 | 4096 | yes | 128 | 30 | 0.227 | 2.103 | 9.27x | 3.5e-05 |
| 1024 | 1024 | no | -1 | 30 | 0.251 | 0.289 | 1.15x | 1.4e-05 |
| 1024 | 1024 (Hkv=32) | yes | -1 | 30 | 0.145 | 0.204 | 1.41x | 3.2e-05 |

All 10 sweep rows pass with v23 errors matching FlashInfer's to the same
order, including the tiny cap=1 saturation stress. The cap costs nothing
measurable (capped rows sit within noise of the uncapped 0.157 ms), the
tanh.approx choice keeps accuracy at ~1e-5, and the window+cap combination
preserves the tile-skipping lead (9.27x at S=4096, wl=128). A CLI spot
check composing everything -- unequal lengths (128/1024), window 64,
cap 30, explicit RoPE offsets 4992/4096 -- passes at 4.7e-05 and 7.15x.

## v24: ALiBi slopes

v24 (`cute_single_prefill_v24.cuh`) derives from v23 and adds ALiBi,
matching FlashInfer's DefaultAttention<use_alibi=true> semantics exactly:
each logit gains `alibi_slopes[query_head] * (kv_idx - q_idx)` on RAW row
indices (not KV-aligned positions -- FlashInfer's LogitsTransform receives
the unpacked query row index). In the base-2 softmax domain the bias is
`slope * log2e * (kv - q)`; the slope is loaded once per CTA (one query
head per CTA) and the bias rides in the existing scale/convert loop, which
switches to the coordinate-aware rowcol view for alibi instantiations. The
flag is recovered from DefaultAttention with a second partial-
specialization trait. ALiBi + soft cap is rejected at COMPILE time:
FlashInfer's own variant double-applies sm_scale in that combination
(sm_scale enters both the ALiBi transform and soft_cap_pre_tanh_scale),
which looks unintentional, so v24 refuses the pairing rather than
replicating ambiguous semantics. Composes with the sliding window,
unequal lengths, and (mechanically, though unconventional) RoPE.

Harness `gqa_cute_dispatched_v24.cu`
(`v24 qo kv Hq Hkv [causal [wl [cap [alibi [q_off k_off]]]]]`, no args =
sweep) runs alibi rows with PosEncodingMode::kNone (ALiBi replaces RoPE)
and the standard slope schedule 2^(-8(i+1)/Hq), non-alibi rows with
kRoPELlama as before:

| qo | kv | causal | wl | alibi | v24 (ms) | FlashInfer (ms) | speedup | v24 err |
|---:|---:|---|---:|---|---:|---:|---:|---:|
| 1024 | 1024 | yes | -1 | no (RoPE) | 0.147 | 0.180 | 1.23x | 2.6e-05 |
| 1024 | 1024 | yes | -1 | no (cap 30) | 0.149 | 0.179 | 1.20x | 2.6e-05 |
| 1024 | 1024 | yes | -1 | yes | 0.138 | 0.157 | 1.14x | 1.5e-04 |
| 4096 | 4096 | yes | -1 | yes | 1.433 | 1.874 | 1.31x | 1.5e-04 |
| 128 | 4096 | yes | -1 | yes | 0.144 | 0.283 | 1.96x | 1.5e-04 |
| 1024 | 1024 | no | -1 | yes | 0.203 | 0.257 | 1.27x | 1.4e-04 |
| 1024 | 1024 (Hkv=32) | yes | -1 | yes | 0.128 | 0.179 | 1.40x | 1.4e-04 |
| 1024 | 1024 (16/4) | yes | -1 | yes | 0.082 | 0.103 | 1.25x | 1.6e-04 |
| 1024 | 1024 | yes | 256 | yes | 0.073 | 0.171 | 2.32x | 1.5e-04 |
| 4096 | 4096 | yes | 128 | yes | 0.203 | 1.974 | 9.74x | 1.5e-04 |

All 10 sweep rows pass; a CLI spot check composing alibi + window 64 +
unequal lengths (128/1024) passes at 1.5e-04 and 6.72x. ALiBi errors sit
at ~1.5e-4 on BOTH implementations (vs ~2e-5 for RoPE rows) -- the bias
magnitude grows with key distance, so this is inherent to the feature at
FP16, not a v24 artifact. Alibi rows run slightly faster than RoPE rows on
both sides since no rotation work is done, and the alibi + window
combination preserves the tile-skipping lead (9.74x at S=4096, wl=128).

## v25: custom masks

v25 (`cute_single_prefill_v25.cuh`) derives from v24 and adds
MaskMode::kCustom with FlashInfer's bit-packed mask layout: bit
(qo_idx * kv_len + kv_idx), LSB-first within each byte, 1 = attend, read
from params.maybe_custom_mask. Under kCustom the key range is the full
[0, kv_len) (the mask's structure is unknown, so no causal tile clipping),
every tile takes the per-element mask path, and the mask bit is ANDed into
the existing validity test with one byte load per element -- the same
access pattern as FlashInfer's LogitsMask. The sliding window's
tile-skipping still applies from below when window_left >= 0, matching
FlashInfer's AND of the two predicates. Composes with RoPE offsets,
unequal lengths, window; the dispatch rejects kCustom with a null mask.

Harness `gqa_cute_dispatched_v25.cu`
(`v25 qo kv Hq Hkv [mask [wl [q_off k_off]]]`, mask 0/1/2 =
none/causal/custom-random; no args = sweep) builds three mask shapes --
causal-equivalent, seeded random (diagonal forced on), and 256-wide
block-diagonal documents -- and validates both implementations against a
mask-aware FP32 reference:

| qo | kv | mask | wl | v25 (ms) | FlashInfer (ms) | speedup | v25 err |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1024 | 1024 | causal (built-in) | -1 | 0.155 | 0.194 | 1.25x | 2.6e-05 |
| 1024 | 1024 | custom = causal | -1 | 0.369 | 0.396 | 1.07x | 2.6e-05 |
| 1024 | 1024 | custom random | -1 | 0.321 | 0.391 | 1.22x | 1.9e-05 |
| 1024 | 1024 | custom block-diag | -1 | 0.367 | 0.377 | 1.03x | 4.5e-05 |
| 2048 | 2048 | custom random | -1 | 1.199 | 1.423 | 1.19x | 1.3e-05 |
| 128 | 1024 | custom random | -1 | 0.074 | 0.152 | 2.06x | 1.7e-05 |
| 1024 | 1024 (Hkv=32) | custom random | -1 | 0.342 | 0.407 | 1.19x | 1.6e-05 |
| 1024 | 1024 | custom random | 256 | 0.255 | 0.391 | 1.53x | 2.3e-05 |

All 8 sweep rows pass; a CLI spot check composing a random custom mask
with window 64, unequal lengths (128/1024), and explicit RoPE offsets
4992/4096 passes at 5.6e-05 and 8.23x. The causal-equivalent bitmap
validates against the same reference as the built-in causal row (2.6e-05
on both), confirming bit-layout agreement with FlashInfer. Custom masking
costs ~2.4x over the built-in causal path on both implementations alike
(full key range + per-element bit tests); a future optimization could
skip QK for tiles whose mask bytes are all zero, which neither
implementation does today.

## v26: split-KV for decode

v26 (`cute_single_prefill_v26.cuh`) derives from v25 and finally uses the
`tmp` workspace argument every version accepted and ignored, following
FlashInfer's split-KV contract. When tmp != nullptr and the base grid
cannot fill the GPU (occupancy heuristic, 256-key chunk floor, cap
kMaxSplitChunksV26 = 64), the KV range splits across gridDim.z chunks;
each CTA runs the normal pipeline over its chunk's tiles intersected with
the causal/window range (empty intersections write empty partials with a
finite -1e30 lse sentinel to keep the merge NaN-free). Per-chunk
NORMALIZED half outputs land in tmp as [chunk][qo][head][D] with a float
base-2 lse tail, and a small merge kernel (one block per (qo, head))
softmax-merges the chunks. tmp == nullptr or a full grid takes the
single-pass path unchanged. Size tmp with SplitKVWorkspaceBytesV26().
Composes with custom masks, ALiBi, soft cap, window, RoPE offsets, and
unequal lengths.

Harness `gqa_cute_dispatched_v26.cu` gives BOTH implementations a
workspace, which also activates FlashInfer's own split path for the first
time in this series (previous harnesses passed tmp = nullptr):

| qo | kv | wl | v26 (ms) | v25 no-split (ms) | FlashInfer+split (ms) | vs FI |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1024 | -1 | 0.024 | 0.051 | 0.014 | 0.58x |
| 1 | 4096 | -1 | 0.058 | 0.193 | 0.020 | 0.35x |
| 1 | 16384 | -1 | 0.205 | 0.755 | 0.042 | 0.20x |
| 1 | 4096 (Hkv=1) | -1 | 0.058 | - | 0.019 | 0.33x |
| 4 | 4096 | -1 | 0.058 | - | 0.020 | 0.34x |
| 16 | 4096 | -1 | 0.059 | 0.188 | 0.033 | 0.57x |
| 64 | 4096 | -1 | 0.068 | - | 0.073 | 1.06x |
| 128 | 4096 | -1 | 0.133 | - | 0.124 | 0.94x |
| 1 | 16384 | 4096 | 0.153 | - | 0.042 | 0.27x |
| 1024 | 1024 | -1 | 0.149 | - | 0.175 | 1.17x |

All rows pass validation (errors 2.3e-06 .. 2.6e-05, matching FlashInfer's
order), plus a spot check composing split + window 64 + unequal lengths
(128/1024) + explicit RoPE offsets at 1.90x. Honest assessment: split-KV
improves v26 over the unsplit v25 by 2.1-3.7x on decode shapes and reaches
parity at qo >= 64, but FlashInfer-with-split still leads 1.7-5x at
qo <= 16. The remaining gap is structural, not parallelism: deeper
chunking (4 waves instead of 2) was measured to change nothing. FlashInfer
packs the group_size query heads of a KV head into one CTA, so each K/V
byte it streams serves 4 query heads and its M-tile is mostly useful rows,
while v26 launches one 64-row CTA per query head with 1 valid row and 4x
the K/V traffic. GQA head packing is the next (v27-scale) piece; it would
also shrink the base grid, letting the same split heuristic cut deeper.
