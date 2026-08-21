/*
 * cute_dispatch::SinglePrefillWithKVCacheDispatched v26.
 *
 * v26 = v25 with split-KV for decode-shaped workloads.
 *
 * With qo_len ~ 1 the base grid is a single M-tile times num_qo_heads --
 * 32 CTAs on an 80-SM GPU -- and each CTA streams the entire KV history,
 * so the GPU idles while a few CTAs crawl. v26 finally uses the `tmp`
 * workspace argument every version has accepted and ignored (FlashInfer's
 * own split-KV contract):
 *
 *   - When tmp != nullptr and the base grid cannot fill the GPU
 *     (occupancy-based heuristic with FlashInfer's 256-key chunk floor,
 *     capped at kMaxSplitChunksV26), the KV range is split into
 *     gridDim.z chunks. Each CTA runs the normal pipeline over its
 *     chunk's tile range intersected with the causal/window range --
 *     empty intersections write empty partials (m = -1e30, d = 0, O = 0).
 *   - Per-chunk NORMALIZED outputs land in tmp as half, laid out
 *     [chunk][qo][head][head_dim], followed by a float base-2 lse tail
 *     [chunk][qo][head] (the same half-partials + lse-tail shape
 *     FlashInfer uses for its tmp buffer).
 *   - A small merge kernel (one block per (qo, head), softmax-merge over
 *     chunks via lse differences) produces the final O and optional lse.
 *     Size tmp with SplitKVWorkspaceBytesV26().
 *   - tmp == nullptr or a grid that already fills the GPU takes the
 *     single-pass path, byte-identical to v25's behavior.
 *
 * Composes with everything below: custom masks, ALiBi, soft cap, sliding
 * window (chunks outside the window write empty partials), RoPE offsets,
 * and unequal lengths.
 *
 * v25 = v24 with custom masks (MaskMode::kCustom).
 *
 * The caller supplies params.maybe_custom_mask, a bit-packed row-major
 * boolean matrix in FlashInfer's layout: bit (qo_idx * kv_len + kv_idx),
 * LSB-first within each byte, 1 = attend. Under MaskMode::kCustom:
 *
 *   - the key range is the full [0, kv_len) (the mask's structure is
 *     unknown, so no causal tile clipping), still bounded from below by
 *     the sliding window's tile skipping when window_left >= 0 --
 *     FlashInfer's LogitsMask likewise ANDs the custom bit with the
 *     window predicate;
 *   - every tile takes the per-element mask path, which ANDs in the
 *     mask bit fetched per element (one byte load through L1/L2, the same
 *     access pattern FlashInfer's LogitsMask uses);
 *   - out-of-range rows/columns are invalid as before, matching
 *     FlashInfer's bounds guard.
 *
 * Composes with RoPE (explicit or implicit offsets), the sliding window,
 * soft cap, and ALiBi. Rows whose mask admits no key inside the window
 * produce a zero output row (denominator 0), as in the other versions.
 *
 * v24 = v23 with ALiBi slopes.
 *
 * When the AttentionVariant requests use_alibi, every logit gains the
 * per-query-head linear position bias before the softmax:
 *
 *     logit = raw * sm_scale + alibi_slopes[query_head] * (kv_idx - q_idx)
 *
 * matching FlashInfer's DefaultAttention exactly: the bias uses RAW row
 * indices (q_idx in [0, qo_len), kv_idx in [0, kv_len)), not KV-aligned
 * positions, and the slope array is indexed by query head. In the base-2
 * softmax domain this is raw * scale_log2 + slope * log2e * (kv - q); the
 * slope is loaded once per CTA (one query head per CTA) and the bias rides
 * in the existing scale/convert loop, now iterating the coordinate-aware
 * rowcol view. ALiBi is a position encoding, so alibi configs typically
 * run with PosEncodingMode::kNone (though the kernel does not forbid
 * combining with RoPE). Composes with the sliding window and
 * unequal-length support.
 *
 * ALiBi + soft cap is rejected at compile time: FlashInfer's own
 * DefaultAttention applies sm_scale twice in that combination (once in the
 * ALiBi transform, again in soft_cap_pre_tanh_scale), which looks
 * unintentional; rather than replicate ambiguous semantics, v26 refuses
 * the pairing.
 *
 * v23 = v22 with logits soft capping (Gemma-style).
 *
 * When the AttentionVariant requests use_logits_soft_cap, every QK logit
 * is squashed through
 *
 *     capped = logits_soft_cap * tanh(raw * sm_scale / logits_soft_cap)
 *
 * before the softmax, exactly matching FlashInfer's DefaultAttention:
 * the pre-tanh factor is sm_scale / logits_soft_cap, the tanh is the
 * PTX tanh.approx.f32 instruction, and the softmax's base-2 scale becomes
 * log2e * logits_soft_cap (sm_scale has already been absorbed before the
 * tanh). Masked positions are still overwritten with -1e30 AFTER the
 * transform, so masking is unaffected by the cap's [-cap, +cap] range.
 *
 * FlashInfer's DefaultAttention does not expose its configuration bools as
 * static members, so the dispatch reads the flag with a partial-
 * specialization trait over DefaultAttention<...> and passes it to the
 * kernel as a compile-time bool; the uncapped instantiation is unchanged
 * down to the instruction level. Composes with v22's sliding window, v21's
 * explicit RoPE offsets, and v20's unequal lengths.
 *
 * v22 = v21 with a validated, tile-skipping sliding window.
 *
 * A per-element window_left test has been carried in the mask since v7,
 * but it was never exercised, and the kv-tile loop always started at tile
 * 0 -- a sliding window paid full-sequence cost. v26 makes the window a
 * real feature:
 *
 *   - Work skipping: with window_left >= 0, query row qpos attends only
 *     keys kpos >= qpos + (kv_len - qo_len) - window_left (FlashInfer's
 *     predicate rearranged). The block-wide minimum is
 *     q0 + causal_offset - window_left, so the pipeline starts at that
 *     key's tile instead of tile 0: prologue, main loop, and prefetch all
 *     run over [t_first, n_kv_tiles). Per-CTA work becomes
 *     O(window_left + kBlockM + kBlockN) regardless of kv_len.
 *   - Precise masking: boundary tiles -- those intersecting some row's
 *     lower bound -- take the per-element mask path; interior tiles skip
 *     it entirely (v21 masked every tile whenever the window was on).
 *   - Semantics match FlashInfer's DefaultAttention with
 *     use_sliding_window=true: the window bounds keys from below only;
 *     the upper bound still comes from the causal mask (non-causal +
 *     window keeps the full upper range). window_left = -1 disables the
 *     window. The online softmax needs no changes: rows whose window has
 *     moved past a boundary tile contribute exp2(-inf) = 0 there.
 *
 * The companion harness gqa_cute_dispatched_v26.cu validates v26 AND
 * FlashInfer's sliding-window variant against a window-aware FP32
 * reference across window sizes, and shows the expected cost scaling
 * (time ~ window size, not kv_len).
 *
 * v21 = v20 with explicit Q/K RoPE offsets.
 *
 * v20 derives RoPE positions implicitly from the two lengths: query row i
 * rotates at i + kv_len - qo_len, key row j at j. v26 decouples the
 * rotation positions from the tensor indices (and from the causal-mask
 * geometry, which continues to use kv_len - qo_len):
 *
 *   - query row i rotates at position q_rope_offset + i,
 *   - key row j rotates at position k_rope_offset + j,
 *
 * where both offsets are runtime arguments of the dispatch. Passing
 * q_rope_offset = kv_len - qo_len and k_rope_offset = 0 (the defaults --
 * q_rope_offset defaults to a sentinel that resolves to kv_len - qo_len)
 * reproduces v20 exactly. Explicit offsets cover cases the implicit rule
 * cannot express: Q/K buffers that hold a window of a longer sequence
 * whose absolute origin is not 0 (paged or offloaded caches), speculative
 * branches re-rotated at a different base, or negative bases. Offsets may
 * be any int32; only the rotation angles change, so performance is
 * identical to v20 by construction. Note that shifting BOTH offsets by a
 * common constant leaves the attention output mathematically unchanged
 * (RoPE scores depend only on position differences); the harness uses this
 * as a cross-check.
 *
 * v20 = v19 with first-class support for unequal qo_len / kv_len and
 * implicit right-aligned RoPE.
 *
 * The intended use is chunked prefill against an existing KV cache: the
 * qo_len query rows are the LAST qo_len tokens of a kv_len-token sequence.
 * No explicit position ids are passed -- positions are implicit in the two
 * lengths:
 *
 *   - query row i sits at absolute position i + kv_len - qo_len, so its
 *     RoPE rotation and its causal horizon both use that offset (the same
 *     convention FlashInfer applies when qo_len != kv_len);
 *   - key/value row j sits at absolute position j and is rotated at j.
 *
 * v19 already threaded causal_offset = kv_len - qo_len through the causal
 *  mask, the per-CTA key limit, and the Q rotation position; v26 promotes
 * that from an untested code path to a supported feature:
 *
 *   - kv_len > qo_len, causal: each CTA's key limit is
 *     min(kv_len, q0 + kBlockM + causal_offset), so a small query chunk
 *     against a long cache streams the whole prefix plus its diagonal band.
 *   - kv_len != qo_len, non-causal: every query attends to all kv_len keys;
 *     RoPE positions may be negative for early queries when kv_len < qo_len
 *     (sin/cos handle that transparently, matching the implicit-alignment
 *     formula).
 *   - kv_len < qo_len, causal: rejected at dispatch, as in FlashInfer --
 *     the trailing queries would have empty attention rows.
 *
 * The companion harness gqa_cute_dispatched_v26.cu takes qo_len and kv_len
 * separately and validates both this kernel and FlashInfer against a
 * right-aligned RoPE FP32 reference.
 *
 * v19 = v18 with direct FP32 PV-tile accumulation.
 *
 * v17 proved the RoPE math but rotated K with synchronous scalar gmem loads
 * inside the staging helper, which destroyed the cp.async pipeline and ran
 * ~2x slower than FlashInfer. v26 follows FlashInfer's
 * q/k_smem_inplace_apply_rotary approach instead:
 *
 *   - K/V (and Q) keep the untouched 16-byte cp.async bulk path.
 *   - After a stage's cp.async data lands (and only then), the K tile is
 *     rotated IN PLACE in shared memory with 16-byte accesses: each thread
 *     owns one 8-half granule of the low head-dim half plus its partner
 *     granule at d + kHeadDim/2, walks the tile's rows, and applies the
 *     half-split rotation with __sincosf. Q is rotated the same way once,
 *     right before its single ldmatrix.
 *   - The per-granule frequencies (8 floats) are computed once per thread
 *     into registers -- no shared-memory frequency table, no per-element
 *     __powf in the loop.
 *
 * Costs relative to the improved v16: one extra __syncthreads() per K tile
 * (rotation writes must be visible to all warps' ldmatrix reads) and
 * 16 __sincosf per thread per tile. Conventions match FlashInfer's
 * kRoPELlama: half-split (NeoX) rotation, query positions aligned to the
 * right edge of the KV sequence (qpos + kv_len - qo_len), frequency
 * rope_rcp_scale * rope_rcp_theta^(2d/D).
 *
 * QK^T retains v18's FP16-accumulate atom. Unlike v18, PV uses
 * SM80_16x8x16_F32F16F16F32_TN, so both the per-tile delta and cross-tile
 * running output accumulate in FP32. The online softmax also remains FP32;
 * only P and V inputs to PV and the final output store are FP16. This is the
 * closest arithmetic match to FlashInfer's FP16-QK-reduction path.
 *
 * v12 = v11 + kBlockN 16 -> 32.
 *
 * Doubling the streamed K/V tile width halves the number of pipeline
 * iterations, __syncthreads() barriers, and softmax passes per key at the
 * cost of larger smem stages (48 KB total, still 2 CTAs/SM).
 *
 * v11 = v10 + swizzled shared-memory layouts.
 *
 * NCU showed v10 issuing ~31.7M shared-memory load bank conflicts per
 * launch: with a 256-byte row pitch, the 8 rows fetched by one ldmatrix all
 * land on the same 4 banks (8-way conflict). v26 stores Q/K/V through the
 * canonical FlashAttention smem atom
 *     Swizzle<3,3,3> o Layout<Shape<_8,_64>, Stride<_64,_1>>
 * tiled to each tile's shape. cp.async writes and ldmatrix reads both go
 * through the swizzled layout, and the transposed V view for the PV mma is
 * the composition of the swizzled layout with a row-major (D, N) relabeling,
 * exactly as in FlashAttention-2.
 *
 * v10 notes (all still apply):
 *
 *   - The tiled mma is 4 warps stacked along M (Shape<_4,_1,_1>) instead of
 *     v7's 2x2. Every softmax row is then owned by exactly one warp, and the
 *     four lanes of a quad hold all columns of that row, so row max / row sum
 *     reduce with two __shfl_xor_sync steps -- no shared-memory sS/sP tiles,
 *     no cross-warp reductions, and no __syncthreads() in the softmax.
 *
 *   - The QK accumulator fragment is converted in-register into the A-operand
 *     fragment of the PV mma (the m16n8k16 C layout regrouped 2 columns at a
 *     time is exactly the m16k16 A layout), the same trick FlashAttention-2
 *     and FlashInfer use. P is never materialized in shared memory.
 *
 *   - The PV mma accumulates directly into the running O fragment after the
 *     in-register rescale, removing v7's separate delta accumulator.
 *
 *   - kBlockM grows 32 -> 64 (4 warps x 16 rows). Each loaded K/V tile now
 *     serves twice as many query rows, halving K/V gmem traffic -- the
 *     L1/L2-traffic gap NCU flagged against FlashInfer.
 *
 *   - Causal masking is only evaluated for K tiles that intersect the
 *     diagonal or the tail; fully-unmasked interior tiles skip the
 *     coordinate arithmetic entirely.
 *
 * K/V still stream through the v7 cp.async double-buffer pipeline; Q is now
 * cp.async'd as part of the first commit group as well. Shared memory drops
 * from ~37 KB to 32 KB (sQ 16K + 2x4K K + 2x4K V).
 *
 * Supported subset is unchanged: FP16, HEAD_DIM in {64, 128, 256},
 * PosEncodingMode::kNone, MaskMode::kCausal/kNone.
 */

#ifndef CUTE_SINGLE_PREFILL_V26_CUH_
#define CUTE_SINGLE_PREFILL_V26_CUH_

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cute/tensor.hpp>

#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/mask.cuh>
#include <flashinfer/attention/variants.cuh>
#include <flashinfer/pos_enc.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <type_traits>

namespace cute_dispatch {

using namespace cute;

#ifndef CUTE_DISPATCH_LOG2E
#define CUTE_DISPATCH_LOG2E
constexpr float kLog2EV26 = 1.4426950408889634f;
#endif
// Finite stand-in for -inf so masked scores never produce inf - inf = NaN.
constexpr float kMaskValueV26 = -1e30f;

template <int kHeadDim>
struct PrefillConfigV26 {
  static_assert(kHeadDim % 16 == 0, "head dim must be a multiple of 16");
  static constexpr int kBlockM = 64;   // 4 warps x 16 rows
  static constexpr int kBlockN = 32;   // streamed K/V tile width
  static constexpr int kThreads = 128;
  static constexpr int kStages = 2;
};

template <int kHeadDim>
struct PrefillSharedStorageV26 {
  using Element = cute::half_t;
  static constexpr int kBlockM = PrefillConfigV26<kHeadDim>::kBlockM;
  static constexpr int kBlockN = PrefillConfigV26<kHeadDim>::kBlockN;
  static constexpr int kStages = PrefillConfigV26<kHeadDim>::kStages;

  Element sQ[kBlockM * kHeadDim];
  Element sK[kStages][kBlockN * kHeadDim];
  Element sV[kStages][kBlockN * kHeadDim];
};

// PTX tanh.approx.f32 (SM75+), the same instruction FlashInfer's math::tanh
// wraps.
__device__ __forceinline__ float tanh_approx_v26(float x) {
  float y;
  asm volatile("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// FlashInfer's DefaultAttention keeps its configuration bools as template
// parameters only; recover use_logits_soft_cap by partial specialization.
template <typename Variant>
struct VariantUsesSoftCapV26 : std::false_type {};
template <bool kMask, bool kWindow, bool kAlibi>
struct VariantUsesSoftCapV26<
    flashinfer::DefaultAttention<kMask, kWindow, /*use_logits_soft_cap=*/true,
                                 kAlibi>> : std::true_type {};

// Recover use_alibi from DefaultAttention the same way.
template <typename Variant>
struct VariantUsesAlibiV26 : std::false_type {};
template <bool kMask, bool kWindow, bool kCap>
struct VariantUsesAlibiV26<flashinfer::DefaultAttention<
    kMask, kWindow, kCap, /*use_alibi=*/true>> : std::true_type {};

constexpr int kMaxSplitChunksV26 = 64;

// Workspace bytes required for the split-KV path: half partial outputs
// [chunk][qo][head][head_dim] plus a float lse tail [chunk][qo][head].
inline size_t SplitKVWorkspaceBytesV26(uint32_t qo_len, uint32_t num_qo_heads,
                                       uint32_t head_dim,
                                       int max_chunks = kMaxSplitChunksV26) {
  const size_t per_chunk = size_t(qo_len) * num_qo_heads;
  return size_t(max_chunks) * per_chunk * (head_dim * sizeof(uint16_t) +
                                           sizeof(float));
}

template <typename Params, uint32_t kHeadDim, flashinfer::MaskMode MASK_MODE,
          flashinfer::PosEncodingMode POS_ENCODING_MODE, bool USE_SOFT_CAP,
          bool USE_ALIBI, bool SPLIT_KV>
__global__ __launch_bounds__(PrefillConfigV26<kHeadDim>::kThreads)
void SinglePrefillWithKVCacheKernelV26(const __grid_constant__ Params params,
                                       const int32_t q_rope_offset,
                                       const int32_t k_rope_offset,
                                       cute::half_t* const split_tmp_o,
                                       float* const split_tmp_lse) {
  constexpr bool kUseRope =
      POS_ENCODING_MODE == flashinfer::PosEncodingMode::kRoPELlama;
  using Element = cute::half_t;

  constexpr uint32_t kBlockM = PrefillConfigV26<kHeadDim>::kBlockM;
  constexpr uint32_t kBlockN = PrefillConfigV26<kHeadDim>::kBlockN;
  constexpr uint32_t kThreads = PrefillConfigV26<kHeadDim>::kThreads;
  constexpr uint32_t kStages = PrefillConfigV26<kHeadDim>::kStages;
  using IntHD_t = Int<(int)kHeadDim>;
  using IntBM_t = Int<(int)kBlockM>;
  using IntBN_t = Int<(int)kBlockN>;
  constexpr auto IntHD = IntHD_t{};
  constexpr auto IntBM = IntBM_t{};
  constexpr auto IntBN = IntBN_t{};

  const uint32_t q0 = blockIdx.x * kBlockM;
  const uint32_t query_head = blockIdx.y;
  const uint32_t chunk_idx = SPLIT_KV ? blockIdx.z : 0;
  const uint32_t num_chunks = SPLIT_KV ? gridDim.z : 1;
  const uint32_t num_qo_heads = params.num_qo_heads;
  const uint32_t num_kv_heads = params.num_kv_heads;
  const uint32_t group_size = num_qo_heads / num_kv_heads;
  const uint32_t kv_head = query_head / group_size;
  const uint32_t tid = threadIdx.x;

  const uint32_t qo_len = params.qo_len;
  const uint32_t kv_len = params.kv_len;
  const int32_t window_left = params.window_left;
  // With soft capping, sm_scale is absorbed into the pre-tanh factor and
  // the softmax's base-2 scale becomes log2e * cap (FlashInfer's split).
  const float scale_log2 = USE_SOFT_CAP
                               ? params.logits_soft_cap * kLog2EV26
                               : params.sm_scale * kLog2EV26;
  const float soft_cap_pre =
      USE_SOFT_CAP ? params.sm_scale / params.logits_soft_cap : 0.0f;
  // One query head per CTA -> one ALiBi slope, pre-scaled into base 2.
  float alibi_slope_log2 = 0.0f;
  if constexpr (USE_ALIBI) {
    alibi_slope_log2 = params.maybe_alibi_slopes[query_head] * kLog2EV26;
  }
  const int causal_offset = int(kv_len) - int(qo_len);

  extern __shared__ char smem_raw[];
  auto& smem = *reinterpret_cast<PrefillSharedStorageV26<kHeadDim>*>(smem_raw);

  auto* q_ptr = reinterpret_cast<const Element*>(params.q);
  auto* k_ptr = reinterpret_cast<const Element*>(params.k);
  auto* v_ptr = reinterpret_cast<const Element*>(params.v);
  auto* o_ptr = reinterpret_cast<Element*>(params.o);

  // ---------------- smem tensors ----------------
  // Swizzled layouts: 8 rows x 64 halfs (128 B) atom with Swizzle<3,3,3>,
  // tiled over each tile shape. Kills the 8-way ldmatrix bank conflicts of
  // the naive 256 B-pitch layout.
  using SmemAtom = decltype(composition(
      Swizzle<3, 3, 3>{}, Layout<Shape<_8, _64>, Stride<_64, _1>>{}));
  auto sQLayout = tile_to_shape(SmemAtom{}, Shape<IntBM_t, IntHD_t>{});
  auto sKVLayout = tile_to_shape(SmemAtom{}, Shape<IntBN_t, IntHD_t>{});
  // Transposed (D, N) relabeling of the swizzled (N, D) V stage.
  auto sVtLayout = composition(
      sKVLayout, make_layout(Shape<IntHD_t, IntBN_t>{}, GenRowMajor{}));
  Tensor sQ = make_tensor(make_smem_ptr(smem.sQ), sQLayout);

  // ---------------- RoPE setup (registers only) ----------------
  // Each thread owns one 8-half granule of the low head-dim half (dims
  // rot_g*8 .. rot_g*8+7) and its rotation partner at +kHeadDim/2, across
  // rows rot_r, rot_r + kRotRows, ... of whichever tile is being rotated.
  // The granule's 8 frequencies live in registers; only __sincosf remains
  // per rotated element.
  constexpr int kHalfDim = int(kHeadDim) / 2;
  constexpr int kGranules = kHalfDim / 8;
  constexpr int kRotRows = int(kThreads) / kGranules;
  const int rot_g = int(tid) % kGranules;
  const int rot_r = int(tid) / kGranules;
  float rope_freq[8];
  if constexpr (kUseRope) {
    CUTE_UNROLL
    for (int j = 0; j < 8; ++j) {
      rope_freq[j] =
          params.rope_rcp_scale *
          __powf(params.rope_rcp_theta,
                 float(2 * (rot_g * 8 + j)) / float(kHeadDim));
    }
  }
  // Rotate rows [0, n_rows) of a swizzled (rows, kHeadDim) smem tile in
  // place; row r uses position pos0 + r. 16-byte loads/stores are safe:
  // Swizzle<3,3,3> permutes whole 8-half granules, never splits one.
  auto rotate_rows_inplace = [&](auto&& sT, int n_rows, int pos0) {
    for (int r = rot_r; r < n_rows; r += kRotRows) {
      const float pos = float(pos0 + r);
      Element* lo_p = &sT(r, rot_g * 8);
      Element* hi_p = &sT(r, kHalfDim + rot_g * 8);
      uint4 lo_v = *reinterpret_cast<uint4*>(lo_p);
      uint4 hi_v = *reinterpret_cast<uint4*>(hi_p);
      __half2* lo_h = reinterpret_cast<__half2*>(&lo_v);
      __half2* hi_h = reinterpret_cast<__half2*>(&hi_v);
      CUTE_UNROLL
      for (int j = 0; j < 4; ++j) {
        float s0, c0, s1, c1;
        __sincosf(pos * rope_freq[2 * j], &s0, &c0);
        __sincosf(pos * rope_freq[2 * j + 1], &s1, &c1);
        const float x0 = __low2float(lo_h[j]), x1 = __high2float(lo_h[j]);
        const float y0 = __low2float(hi_h[j]), y1 = __high2float(hi_h[j]);
        lo_h[j] = __floats2half2_rn(x0 * c0 - y0 * s0, x1 * c1 - y1 * s1);
        hi_h[j] = __floats2half2_rn(y0 * c0 + x0 * s0, y1 * c1 + x1 * s1);
      }
      *reinterpret_cast<uint4*>(lo_p) = lo_v;
      *reinterpret_cast<uint4*>(hi_p) = hi_v;
    }
  };

  // ---------------- mma setup ----------------
  // 4 warps stacked along M: each warp exclusively owns 16 of the 64 rows,
  // which is what lets the softmax reductions stay inside one warp.
  using MmaAtomQK = MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>;
  using TiledMmaQK =
      decltype(make_tiled_mma(MmaAtomQK{}, Layout<Shape<_4, _1, _1>>{}));
  TiledMmaQK tiled_mma_qk;
  ThrMMA thr_mma_qk = tiled_mma_qk.get_slice(tid);
  using MmaAtomPV = MMA_Atom<SM80_16x8x16_F32F16F16F32_TN>;
  using TiledMmaPV =
      decltype(make_tiled_mma(MmaAtomPV{}, Layout<Shape<_4, _1, _1>>{}));
  TiledMmaPV tiled_mma_pv;
  ThrMMA thr_mma_pv = tiled_mma_pv.get_slice(tid);

  using S2RCopyAtomA = Copy_Atom<SM75_U32x4_LDSM_N, Element>;
  using S2RCopyAtomB = Copy_Atom<SM75_U32x2_LDSM_N, Element>;
  using S2RCopyAtomBt = Copy_Atom<SM75_U16x4_LDSM_T, Element>;
  TiledCopy s2r_copy_a = make_tiled_copy_A(S2RCopyAtomA{}, tiled_mma_qk);
  ThrCopy s2r_thr_a = s2r_copy_a.get_slice(tid);
  TiledCopy s2r_copy_b = make_tiled_copy_B(S2RCopyAtomB{}, tiled_mma_qk);
  ThrCopy s2r_thr_b = s2r_copy_b.get_slice(tid);
  TiledCopy s2r_copy_bt = make_tiled_copy_B(S2RCopyAtomBt{}, tiled_mma_pv);
  ThrCopy s2r_thr_bt = s2r_copy_bt.get_slice(tid);

  // ---------------- gmem->smem cp.async setup ----------------
  // 16-byte cp.async.cg. 128 threads in a (8 rows x 16 cols-of-8-halfs)
  // map: one invocation covers (8, 128) halfs, so a 16x128 K/V tile takes
  // two invocations and a 64x128 Q tile takes eight.
  using GmemCopyAtom = Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>, Element>;
  TiledCopy gmem_copy_kv = make_tiled_copy(
      GmemCopyAtom{},
      Layout<Shape<_8, _16>, Stride<_16, _1>>{},
      Layout<Shape<_1, _8>>{});
  ThrCopy thr_gmem_kv = gmem_copy_kv.get_slice(tid);

  // ---------------- load Q (cp.async, part of the first commit group) ----
  {
    const bool q_full = (q0 + kBlockM) <= qo_len;
    Tensor gQ_tile = make_tensor(
        make_gmem_ptr(q_ptr + size_t(q0) * params.q_stride_n +
                      size_t(query_head) * params.q_stride_h),
        make_layout(make_shape(IntBM, IntHD),
                    make_stride(int(params.q_stride_n), Int<1>{})));
    if (q_full) {
      Tensor tXgQ = thr_gmem_kv.partition_S(gQ_tile);
      Tensor tXsQ = thr_gmem_kv.partition_D(sQ);
      copy(gmem_copy_kv, tXgQ, tXsQ);
    } else {
      for (int lin = int(tid); lin < int(kBlockM * kHeadDim); lin += int(kThreads)) {
        const int row = lin / int(kHeadDim);
        const int d = lin - row * int(kHeadDim);
        const int qpos = int(q0) + row;
        sQ(row, d) = (qpos < int(qo_len)) ? gQ_tile(row, d) : Element(0.0f);
      }
    }
  }

  // ---------------- helper: issue cp.async for one K/V tile ----------------
  auto issue_kv_tile = [&](int kv_tile_start, int stage) {
    const size_t k_off = size_t(kv_tile_start) * params.k_stride_n +
                         size_t(kv_head) * params.k_stride_h;
    const size_t v_off = size_t(kv_tile_start) * params.v_stride_n +
                         size_t(kv_head) * params.v_stride_h;
    Tensor gK_tile = make_tensor(
        make_gmem_ptr(k_ptr + k_off),
        make_layout(make_shape(IntBN, IntHD),
                    make_stride(int(params.k_stride_n), Int<1>{})));
    Tensor gV_tile = make_tensor(
        make_gmem_ptr(v_ptr + v_off),
        make_layout(make_shape(IntBN, IntHD),
                    make_stride(int(params.v_stride_n), Int<1>{})));
    Tensor sK_stage = make_tensor(make_smem_ptr(&smem.sK[stage][0]), sKVLayout);
    Tensor sV_stage = make_tensor(make_smem_ptr(&smem.sV[stage][0]), sKVLayout);

    const int valid_n = ::max(0, ::min(int(kBlockN), int(kv_len) - kv_tile_start));
    const bool full_tile = (valid_n == int(kBlockN));

    if (full_tile) {
      Tensor tXgK = thr_gmem_kv.partition_S(gK_tile);
      Tensor tXsK = thr_gmem_kv.partition_D(sK_stage);
      copy(gmem_copy_kv, tXgK, tXsK);
      Tensor tXgV = thr_gmem_kv.partition_S(gV_tile);
      Tensor tXsV = thr_gmem_kv.partition_D(sV_stage);
      copy(gmem_copy_kv, tXgV, tXsV);
    } else {
      const int total = int(kBlockN * kHeadDim);
      for (int lin = int(tid); lin < total; lin += int(kThreads)) {
        const int n = lin / int(kHeadDim);
        const int d = lin - n * int(kHeadDim);
        sK_stage(n, d) = (n < valid_n) ? gK_tile(n, d) : Element(0.0f);
        sV_stage(n, d) = (n < valid_n) ? gV_tile(n, d) : Element(0.0f);
      }
    }
    cp_async_fence();
  };

  // ---------------- main loop setup ----------------
  const int key_limit =
      (MASK_MODE == flashinfer::MaskMode::kCausal)
          ? ::min(int(kv_len), int(q0) + int(kBlockM) + causal_offset)
          : int(kv_len);
  const int n_kv_tiles = (key_limit + int(kBlockN) - 1) / int(kBlockN);
  // Sliding window: no row of this block attends below
  // q0 + causal_offset - window_left, so start the pipeline at that tile.
  const int t_first =
      (window_left >= 0)
          ? ::max(0, int(q0) + causal_offset - window_left) / int(kBlockN)
          : 0;

  // Prologue: {Q, K0, V0} form commit group 0, {K1, V1} group 1.
  // Split-KV: this CTA covers only its chunk's tile range, intersected
  // with the causal/window range. An empty intersection falls through the
  // loop and writes empty partials.
  int loop_begin = t_first, loop_end = n_kv_tiles;
  if constexpr (SPLIT_KV) {
    const int total_tiles = (int(kv_len) + int(kBlockN) - 1) / int(kBlockN);
    const int tiles_per_chunk =
        (total_tiles + int(num_chunks) - 1) / int(num_chunks);
    loop_begin = ::max(loop_begin, int(chunk_idx) * tiles_per_chunk);
    loop_end = ::min(loop_end, (int(chunk_idx) + 1) * tiles_per_chunk);
  }

  if (loop_end > loop_begin) issue_kv_tile(loop_begin * int(kBlockN), 0);
  if (loop_end > loop_begin + 1) issue_kv_tile((loop_begin + 1) * int(kBlockN), 1);

  // ---------------- register state ----------------
  // O accumulator and per-row softmax state. Each thread owns the same two
  // logical rows in every C-shaped fragment: rows (warp*16 + lane/4) and
  // (warp*16 + lane/4 + 8). The four quad lanes replicate the row state.
  // Per-tile PV output and the running output both accumulate in FP32.
  Tensor tCrDelta = partition_fragment_C(tiled_mma_pv, Shape<IntBM_t, IntHD_t>{});
  Tensor tCrO = make_fragment_like<float>(tCrDelta);
  clear(tCrO);
  float row_max[2] = {kMaskValueV26, kMaskValueV26};
  float row_sum[2] = {0.0f, 0.0f};

  // Row/col coordinates of the score fragment, viewed as (row-pair, col).
  Tensor cS = make_identity_tensor(Shape<IntBM_t, IntBN_t>{});
  Tensor tCcS = thr_mma_qk.partition_C(cS);
  // ((2,2), MMA_M, MMA_N) -> ((2, MMA_M), (2, MMA_N)) rows x cols view.
  auto rowcol = [](auto&& acc) {
    auto l = logical_divide(acc.layout(), Shape<Shape<Underscore, Underscore>>{});
    return make_tensor(acc.data(),
                       make_layout(make_layout(get<0, 1>(l), get<1>(l)),
                                   make_layout(get<0, 0>(l), get<2>(l))));
  };
  Tensor tCcS_rc = rowcol(tCcS);

  Tensor tCrQ = thr_mma_qk.partition_fragment_A(sQ);
  Tensor tXsQ = s2r_thr_a.partition_S(sQ);
  Tensor tXrQ = s2r_thr_a.retile_D(tCrQ);

  bool q_loaded = false;
  int read_stage = 0;

  // ---------------- main loop ----------------
  for (int t = loop_begin; t < loop_end; ++t) {
    const int kv_tile_start = t * int(kBlockN);
    const int valid_n = ::max(0, ::min(int(kBlockN), int(kv_len) - kv_tile_start));

    cp_async_wait<int(kStages) - 1>();
    __syncthreads();

    Tensor sK_cur = make_tensor(make_smem_ptr(&smem.sK[read_stage][0]), sKVLayout);
    // Logical (D, N) transposed view of the native (N, D) swizzled V stage.
    Tensor sVt_cur = make_tensor(make_smem_ptr(&smem.sV[read_stage][0]), sVtLayout);

    if constexpr (kUseRope) {
      // Rotate the freshly landed K tile (and, on the first pass, Q) in
      // place, then make the writes visible to every warp's ldmatrix.
      if (!q_loaded) {
        rotate_rows_inplace(sQ, int(kBlockM), int(q0) + int(q_rope_offset));
      }
      rotate_rows_inplace(sK_cur, int(kBlockN), kv_tile_start + int(k_rope_offset));
      __syncthreads();
    }

    if (!q_loaded) {
      // Q landed with commit group 0; pull it into registers once.
      copy(s2r_copy_a, tXsQ, tXrQ);
      q_loaded = true;
    }

    // ---- S = Q @ K^T ----
    Tensor tCrK = thr_mma_qk.partition_fragment_B(sK_cur);
    Tensor tXsK = s2r_thr_b.partition_S(sK_cur);
    Tensor tXrK = s2r_thr_b.retile_D(tCrK);
    copy(s2r_copy_b, tXsK, tXrK);
    Tensor tCrS = partition_fragment_C(tiled_mma_qk, Shape<IntBM_t, IntBN_t>{});
    clear(tCrS);
    gemm(tiled_mma_qk, tCrQ, tCrK, tCrS);

    // Prefetch V fragment while the softmax runs.
    Tensor tCrVt = thr_mma_pv.partition_fragment_B(sVt_cur);
    Tensor tXsVt = s2r_thr_bt.partition_S(sVt_cur);
    Tensor tXrVt = s2r_thr_bt.retile_D(tCrVt);
    copy(s2r_copy_bt, tXsVt, tXrVt);

    // ---- scale (+ soft cap / ALiBi bias) + mask (FP32 scratch fragment) ----
    Tensor tCrSf = make_fragment_like<float>(tCrS);
    Tensor tCrS_rc = rowcol(tCrS);
    Tensor tCrSf_rc = rowcol(tCrSf);
    if constexpr (USE_ALIBI) {
      // Bias uses raw row indices, matching FlashInfer's LogitsTransform.
      CUTE_UNROLL
      for (int r = 0; r < size<0>(tCrSf_rc); ++r) {
        const int qpos = int(q0) + get<0>(tCcS_rc(r, 0));
        CUTE_UNROLL
        for (int c = 0; c < size<1>(tCrSf_rc); ++c) {
          const int kpos = kv_tile_start + get<1>(tCcS_rc(0, c));
          tCrSf_rc(r, c) = float(tCrS_rc(r, c)) * scale_log2 +
                           alibi_slope_log2 * float(kpos - qpos);
        }
      }
    } else {
      CUTE_UNROLL
      for (int i = 0; i < size(tCrS); ++i) {
        if constexpr (USE_SOFT_CAP) {
          tCrSf(i) = tanh_approx_v26(float(tCrS(i)) * soft_cap_pre) * scale_log2;
        } else {
          tCrSf(i) = float(tCrS(i)) * scale_log2;
        }
      }
    }
    const bool tail_tile = valid_n < int(kBlockN) || (q0 + kBlockM) > qo_len;
    // Window masking is only needed on tiles that intersect some row's
    // lower bound (rows q0 .. q0+kBlockM-1 have bounds up to
    // q0 + kBlockM - 1 + causal_offset - window_left).
    bool need_mask =
        tail_tile ||
        (window_left >= 0 &&
         kv_tile_start < int(q0) + int(kBlockM) + causal_offset - window_left);
    if constexpr (MASK_MODE == flashinfer::MaskMode::kCustom) {
      // The custom mask's structure is unknown; test every element.
      need_mask = true;
    }
    if constexpr (MASK_MODE == flashinfer::MaskMode::kCausal) {
      // Only tiles that reach past the diagonal of the first row need the
      // per-element causal test.
      need_mask = need_mask ||
                  (kv_tile_start + int(kBlockN) > int(q0) + 1 + causal_offset);
    }
    if (need_mask) {
      CUTE_UNROLL
      for (int r = 0; r < size<0>(tCrSf_rc); ++r) {
        const int qpos = int(q0) + get<0>(tCcS_rc(r, 0));
        CUTE_UNROLL
        for (int c = 0; c < size<1>(tCrSf_rc); ++c) {
          const int kpos = kv_tile_start + get<1>(tCcS_rc(0, c));
          bool valid = kpos < int(kv_len) && qpos < int(qo_len);
          if constexpr (MASK_MODE == flashinfer::MaskMode::kCustom) {
            if (valid) {
              // FlashInfer layout: bit (qpos * kv_len + kpos), LSB-first.
              const uint64_t bit_off =
                  uint64_t(qpos) * uint64_t(kv_len) + uint64_t(kpos);
              valid = (params.maybe_custom_mask[bit_off >> 3] >>
                       (bit_off & 7)) & 1;
            }
          }
          if constexpr (MASK_MODE == flashinfer::MaskMode::kCausal) {
            valid = valid && (kpos <= qpos + causal_offset);
          }
          if (window_left >= 0) {
            valid = valid &&
                    (kpos + int(qo_len) + window_left >= int(kv_len) + qpos);
          }
          if (!valid) tCrSf_rc(r, c) = kMaskValueV26;
        }
      }
    }

    // ---- online softmax, entirely in registers ----
    float scale[2];
    CUTE_UNROLL
    for (int r = 0; r < 2; ++r) {
      float m_new = row_max[r];
      CUTE_UNROLL
      for (int c = 0; c < size<1>(tCrSf_rc); ++c) {
        m_new = fmaxf(m_new, tCrSf_rc(r, c));
      }
      m_new = fmaxf(m_new, __shfl_xor_sync(0xffffffffu, m_new, 1));
      m_new = fmaxf(m_new, __shfl_xor_sync(0xffffffffu, m_new, 2));
      scale[r] = exp2f(row_max[r] - m_new);
      float local_sum = 0.0f;
      CUTE_UNROLL
      for (int c = 0; c < size<1>(tCrSf_rc); ++c) {
        const float p = exp2f(tCrSf_rc(r, c) - m_new);
        tCrS_rc(r, c) = Element(p);
        local_sum += p;
      }
      // Per-thread partial sum over this thread's columns; reduced across
      // the quad only at the epilogue.
      row_sum[r] = row_sum[r] * scale[r] + local_sum;
      row_max[r] = m_new;
    }

    // The half score fragment already holds P; view it with the A-operand
    // layout: ((2,2), MMA_M, (2, MMA_N/2)) regrouped to
    // ((2,2,2), MMA_M, MMA_N/2).
    auto pl = logical_divide(tCrS.layout(), Shape<Underscore, Underscore, _2>{});
    Tensor tCrP_A = make_tensor(
        tCrS.data(),
        make_layout(make_layout(get<0>(pl), get<2, 0>(pl)), get<1>(pl),
                    get<2, 1>(pl)));

    // ---- delta = P @ V^T (FP32 acc), then O = O * scale + delta ----
    clear(tCrDelta);
    gemm(tiled_mma_pv, tCrP_A, tCrVt, tCrDelta);
    Tensor tCrO_rc = rowcol(tCrO);
    Tensor tCrDelta_rc = rowcol(tCrDelta);
    CUTE_UNROLL
    for (int r = 0; r < 2; ++r) {
      CUTE_UNROLL
      for (int c = 0; c < size<1>(tCrO_rc); ++c) {
        tCrO_rc(r, c) = tCrO_rc(r, c) * scale[r] + tCrDelta_rc(r, c);
      }
    }
    __syncthreads();  // all smem reads of read_stage are complete

    if (t + int(kStages) < loop_end) {
      issue_kv_tile((t + int(kStages)) * int(kBlockN), read_stage);
    }
    read_stage = (read_stage + 1) % int(kStages);
  }

  // ---------------- finalize & writeback ----------------
  // Complete the row sums across the quad (each thread held a partial over
  // its own columns).
  CUTE_UNROLL
  for (int r = 0; r < 2; ++r) {
    row_sum[r] += __shfl_xor_sync(0xffffffffu, row_sum[r], 1);
    row_sum[r] += __shfl_xor_sync(0xffffffffu, row_sum[r], 2);
  }

  Tensor cO = make_identity_tensor(Shape<IntBM_t, IntHD_t>{});
  Tensor tCcO = thr_mma_pv.partition_C(cO);
  Tensor tCcO_rc = rowcol(tCcO);
  Tensor tCrO_rc = rowcol(tCrO);

  // Split-KV chunks write their normalized partial to the workspace slice
  // [chunk][qo][head][D], which has the same (row, d) strides as O itself.
  Element* gO_ptr =
      SPLIT_KV
          ? split_tmp_o + ((size_t(chunk_idx) * qo_len + q0) * num_qo_heads +
                           query_head) * kHeadDim
          : o_ptr + (size_t(q0) * num_qo_heads + query_head) * kHeadDim;
  auto gO_layout =
      make_layout(make_shape(IntBM, IntHD),
                  make_stride(int(num_qo_heads * kHeadDim), Int<1>{}));
  Tensor gO_tile = make_tensor(make_gmem_ptr(gO_ptr), gO_layout);
  Tensor tCgO = thr_mma_pv.partition_C(gO_tile);
  Tensor tCgO_rc = rowcol(tCgO);

  CUTE_UNROLL
  for (int r = 0; r < 2; ++r) {
    const int qpos = int(q0) + get<0>(tCcO_rc(r, 0));
    const float denom = row_sum[r];
    const float inv = (denom > 0.0f) ? 1.0f / denom : 0.0f;
    if (qpos < int(qo_len)) {
      CUTE_UNROLL
      for (int c = 0; c < size<1>(tCrO_rc); ++c) {
        tCgO_rc(r, c) = Element(float(tCrO_rc(r, c)) * inv);
      }
    }
  }

  if (SPLIT_KV || params.lse != nullptr) {
    const int lane = int(tid) & 31;
    if ((lane & 3) == 0) {
      CUTE_UNROLL
      for (int r = 0; r < 2; ++r) {
        const int qpos = int(q0) + get<0>(tCcO_rc(r, 0));
        if (qpos < int(qo_len)) {
          const float d = row_sum[r];
          const float m = row_max[r];
          if constexpr (SPLIT_KV) {
            // Finite sentinel: the merge kernel takes exp2 of lse
            // differences, and -inf - -inf would be NaN.
            split_tmp_lse[(size_t(chunk_idx) * qo_len + qpos) * num_qo_heads +
                          query_head] = (d > 0.0f) ? (m + log2f(d)) : -1e30f;
          } else {
            const float lse_val = (d > 0.0f) ? (m + log2f(d)) : -INFINITY;
            params.lse[size_t(qpos) * num_qo_heads + query_head] = lse_val;
          }
        }
      }
    }
  }
}

// Merge the per-chunk normalized partials: one block per (qo, head),
// softmax-merge over chunks via base-2 lse differences.
template <typename Element, uint32_t kHeadDim>
__global__ void SplitKVMergeKernelV26(const Element* __restrict__ tmp_o,
                                      const float* __restrict__ tmp_lse,
                                      Element* __restrict__ o,
                                      float* __restrict__ lse,
                                      const uint32_t qo_len,
                                      const uint32_t num_qo_heads,
                                      const uint32_t num_chunks) {
  const uint32_t qpos = blockIdx.x;
  const uint32_t head = blockIdx.y;
  const size_t row = size_t(qpos) * num_qo_heads + head;

  float m = -1e30f;
  for (uint32_t z = 0; z < num_chunks; ++z) {
    m = fmaxf(m, tmp_lse[(size_t(z) * qo_len + qpos) * num_qo_heads + head]);
  }
  float dsum = 0.0f;
  for (uint32_t z = 0; z < num_chunks; ++z) {
    dsum += exp2f(tmp_lse[(size_t(z) * qo_len + qpos) * num_qo_heads + head] -
                  m);
  }
  const float lse_glob = m + log2f(dsum);

  for (uint32_t d = threadIdx.x; d < kHeadDim; d += blockDim.x) {
    float acc = 0.0f;
    for (uint32_t z = 0; z < num_chunks; ++z) {
      const float w = exp2f(
          tmp_lse[(size_t(z) * qo_len + qpos) * num_qo_heads + head] -
          lse_glob);
      acc += w * float(tmp_o[((size_t(z) * qo_len + qpos) * num_qo_heads +
                              head) * kHeadDim + d]);
    }
    o[row * kHeadDim + d] = Element(acc);
  }
  if (lse != nullptr && threadIdx.x == 0) {
    lse[row] = lse_glob;
  }
}

// Sentinel: resolve q_rope_offset to the implicit right-aligned value
// kv_len - qo_len at dispatch time.
constexpr int32_t kImplicitQRopeOffsetV26 = INT32_MIN;

// q_rope_offset / k_rope_offset: absolute RoPE position of query row 0 and
// key row 0. The defaults reproduce v20's implicit right-aligned behavior.
// Ignored under PosEncodingMode::kNone.
template <uint32_t HEAD_DIM_QK, uint32_t HEAD_DIM_VO,
          flashinfer::PosEncodingMode POS_ENCODING_MODE,
          bool USE_FP16_QK_REDUCTION, flashinfer::MaskMode MASK_MODE,
          typename AttentionVariant, typename Params>
cudaError_t SinglePrefillWithKVCacheDispatchedV26(
    Params params, typename Params::DTypeO* tmp, cudaStream_t stream,
    int32_t q_rope_offset = kImplicitQRopeOffsetV26,
    int32_t k_rope_offset = 0) {
  static_assert(HEAD_DIM_QK == HEAD_DIM_VO,
                "cute_dispatch v26: HEAD_DIM_QK must equal HEAD_DIM_VO");
  static_assert(HEAD_DIM_QK == 64 || HEAD_DIM_QK == 128 || HEAD_DIM_QK == 256,
                "cute_dispatch v26: head_dim must be 64, 128 or 256");
  static_assert(POS_ENCODING_MODE == flashinfer::PosEncodingMode::kNone ||
                    POS_ENCODING_MODE == flashinfer::PosEncodingMode::kRoPELlama,
                "cute_dispatch v26: only kNone/kRoPELlama are implemented");
  static_assert(std::is_same<typename Params::DTypeQ, half>::value &&
                    std::is_same<typename Params::DTypeKV, half>::value &&
                    std::is_same<typename Params::DTypeO, half>::value,
                "cute_dispatch v26: only FP16 (half) Q/K/V/O are supported");
  static_assert(MASK_MODE == flashinfer::MaskMode::kCausal ||
                    MASK_MODE == flashinfer::MaskMode::kNone ||
                    MASK_MODE == flashinfer::MaskMode::kCustom,
                "cute_dispatch v26: only kCausal/kNone/kCustom mask modes are "
                "supported");
  (void)USE_FP16_QK_REDUCTION;
  (void)tmp;

  if (MASK_MODE == flashinfer::MaskMode::kCausal && params.kv_len < params.qo_len) {
    std::fprintf(stderr,
                 "cute_dispatch v26: under MaskMode::kCausal, kv_len (%u) must "
                 "be >= qo_len (%u)\n",
                 params.kv_len, params.qo_len);
    return cudaErrorInvalidValue;
  }
  if (params.num_qo_heads % params.num_kv_heads != 0) {
    std::fprintf(stderr,
                 "cute_dispatch v26: num_qo_heads (%u) must be divisible by "
                 "num_kv_heads (%u)\n",
                 params.num_qo_heads, params.num_kv_heads);
    return cudaErrorInvalidValue;
  }

  constexpr int kHeadDim = int(HEAD_DIM_QK);
  constexpr int kThreads = PrefillConfigV26<kHeadDim>::kThreads;
  constexpr int kBlockM = PrefillConfigV26<kHeadDim>::kBlockM;
  constexpr bool kUseSoftCap = VariantUsesSoftCapV26<AttentionVariant>::value;
  constexpr bool kUseAlibi = VariantUsesAlibiV26<AttentionVariant>::value;
  static_assert(!(kUseSoftCap && kUseAlibi),
                "cute_dispatch v26: ALiBi + logits soft cap is not supported "
                "(FlashInfer's DefaultAttention double-applies sm_scale in "
                "this combination; the pairing is refused rather than "
                "replicating ambiguous semantics)");
  if (kUseSoftCap && !(params.logits_soft_cap > 0.0f)) {
    std::fprintf(stderr,
                 "cute_dispatch v26: use_logits_soft_cap variants require "
                 "logits_soft_cap > 0 (got %f)\n",
                 double(params.logits_soft_cap));
    return cudaErrorInvalidValue;
  }
  if (kUseAlibi && params.maybe_alibi_slopes == nullptr) {
    std::fprintf(stderr,
                 "cute_dispatch v26: use_alibi variants require a non-null "
                 "maybe_alibi_slopes array\n");
    return cudaErrorInvalidValue;
  }
  if (MASK_MODE == flashinfer::MaskMode::kCustom &&
      params.maybe_custom_mask == nullptr) {
    std::fprintf(stderr,
                 "cute_dispatch v26: MaskMode::kCustom requires a non-null "
                 "maybe_custom_mask bitmap\n");
    return cudaErrorInvalidValue;
  }
  auto kernel = SinglePrefillWithKVCacheKernelV26<Params, HEAD_DIM_QK, MASK_MODE,
                                                  POS_ENCODING_MODE, kUseSoftCap,
                                                  kUseAlibi, /*SPLIT_KV=*/false>;
  auto kernel_split =
      SinglePrefillWithKVCacheKernelV26<Params, HEAD_DIM_QK, MASK_MODE,
                                        POS_ENCODING_MODE, kUseSoftCap,
                                        kUseAlibi, /*SPLIT_KV=*/true>;
  const size_t smem_bytes = sizeof(PrefillSharedStorageV26<kHeadDim>);

  static bool attribute_set = false;
  if (!attribute_set) {
    cudaError_t err = cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem_bytes));
    if (err != cudaSuccess) return err;
    err = cudaFuncSetAttribute(
        kernel_split, cudaFuncAttributeMaxDynamicSharedMemorySize,
        int(smem_bytes));
    if (err != cudaSuccess) return err;
    attribute_set = true;
  }

  if (q_rope_offset == kImplicitQRopeOffsetV26) {
    q_rope_offset = int32_t(params.kv_len) - int32_t(params.qo_len);
  }

  const uint32_t grid_x = (params.qo_len + kBlockM - 1) / kBlockM;

  // Split-KV decision (FlashInfer's shape): split only when the caller
  // provided a workspace AND the base grid cannot fill the GPU; chunks are
  // at least 256 keys.
  int num_chunks = 1;
  if (tmp != nullptr) {
    static int num_sm = 0;
    if (num_sm == 0) {
      int dev = 0;
      cudaGetDevice(&dev);
      cudaDeviceGetAttribute(&num_sm, cudaDevAttrMultiProcessorCount, dev);
    }
    // Two CTAs of this kernel fit per SM (48 KB smem of ~100 KB). Deeper
    // splits were measured to change nothing -- the decode gap that
    // remains is K/V traffic (no GQA head packing), not parallelism.
    const uint32_t base_ctas = grid_x * params.num_qo_heads;
    const uint32_t capacity = 2u * uint32_t(num_sm);
    if (base_ctas < capacity) {
      const uint32_t max_chunks =
          ::min(uint32_t(kMaxSplitChunksV26), capacity / base_ctas);
      const uint32_t chunk_keys =
          ::max((params.kv_len + max_chunks - 1) / max_chunks, 256u);
      num_chunks = int((params.kv_len + chunk_keys - 1) / chunk_keys);
    }
  }

  if (num_chunks <= 1) {
    const dim3 grid(grid_x, params.num_qo_heads);
    kernel<<<grid, kThreads, smem_bytes, stream>>>(
        params, q_rope_offset, k_rope_offset, nullptr, nullptr);
    return cudaGetLastError();
  }

  auto* tmp_o = reinterpret_cast<cute::half_t*>(tmp);
  auto* tmp_lse = reinterpret_cast<float*>(
      tmp_o + size_t(num_chunks) * params.qo_len * params.num_qo_heads *
                  HEAD_DIM_VO);
  const dim3 grid(grid_x, params.num_qo_heads, num_chunks);
  kernel_split<<<grid, kThreads, smem_bytes, stream>>>(
      params, q_rope_offset, k_rope_offset, tmp_o, tmp_lse);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  const dim3 merge_grid(params.qo_len, params.num_qo_heads);
  const uint32_t merge_threads = ::min(HEAD_DIM_VO, 128u);
  SplitKVMergeKernelV26<cute::half_t, HEAD_DIM_VO>
      <<<merge_grid, merge_threads, 0, stream>>>(
          tmp_o, tmp_lse, reinterpret_cast<cute::half_t*>(params.o),
          params.lse, params.qo_len, params.num_qo_heads,
          uint32_t(num_chunks));
  return cudaGetLastError();
}

}  // namespace cute_dispatch

#endif  // CUTE_SINGLE_PREFILL_V26_CUH_
