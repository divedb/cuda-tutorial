/*
 * CuTe-based drop-in replacement for
 * flashinfer::SinglePrefillWithKVCacheDispatched.
 *
 * The public entry point,
 *
 *   cute_dispatch::SinglePrefillWithKVCacheDispatched<
 *       HEAD_DIM_QK, HEAD_DIM_VO, POS_ENCODING_MODE,
 *       USE_FP16_QK_REDUCTION, MASK_MODE, AttentionVariant>(
 *       params, tmp, stream);
 *
 * is signature-compatible with the FlashInfer function of the same name
 * (see third_party/flashinfer/include/flashinfer/attention/prefill.cuh).
 * It accepts a flashinfer::SinglePrefillParams<...> and uses the same
 * MaskMode / PosEncodingMode enums, so call sites can switch backends by
 * changing only the namespace.
 *
 * The implementation is a FlashAttention-2-style kernel built from CuTe
 * (CUTLASS) primitives: a TiledMma assembled from SM80_16x8x16_F32F16F16F32_TN
 * atoms computes both S=QK^T and O+=PV on tensor cores, while an online
 * softmax avoids materializing the S x S score matrix. It is a close
 * cousin of gqa_cute_v2.cu, factored so the head dimension, mask mode and
 * sm_scale are driven by the dispatch template parameters and the params
 * struct rather than by file-scope constants.
 *
 * Supported subset of FlashInfer's dispatch surface:
 *   - DTypeQ = DTypeKV = DTypeO = half (FP16).
 *   - HEAD_DIM_QK == HEAD_DIM_VO in {64, 128, 256}.
 *   - POS_ENCODING_MODE == PosEncodingMode::kNone (no fused RoPE/ALiBi).
 *   - MASK_MODE in {MaskMode::kNone, MaskMode::kCausal}.
 *   - USE_FP16_QK_REDUCTION is accepted but ignored: the QK accumulation
 *     always runs in FP32 (the more accurate mode).
 *   - The split-kv `tmp` path is not implemented; `tmp` is ignored and the
 *     kernel always launches the non-partitioned grid.
 *   - window_left >= 0 selects a sliding-window lower bound on kv_idx.
 *   - params.lse, when non-null, is filled with the per-query logsumexp
 *     in FlashInfer's base-2 convention (log2(d) + m).
 */

#ifndef CUTE_SINGLE_PREFILL_CUH_
#define CUTE_SINGLE_PREFILL_CUH_

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cute/tensor.hpp>

#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/mask.cuh>
#include <flashinfer/pos_enc.cuh>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <type_traits>

namespace cute_dispatch {

using namespace cute;

// log2(e); FlashInfer bakes this into sm_scale so its softmax runs in base 2.
constexpr float kLog2E = 1.4426950408889634f;

// Static tile configuration. 256 threads = 8 warps, partitioned by the
// TiledMma AtomLayout (4,2,1) into 4 M-warps x 2 N-warps. With BLOCK_M=64
// and BLOCK_N=32 the tile fits the atom's natural 64x16 footprint.
template <int kHeadDim>
struct PrefillConfig {
  static_assert(kHeadDim % 16 == 0, "head dim must be a multiple of 16");
  static constexpr int kBlockM = 64;
  static constexpr int kBlockN = 32;
  static constexpr int kThreads = 256;
  static constexpr int kVtPad = 0;
  static constexpr int kSPad = 8;
};

template <int kHeadDim>
struct PrefillSharedStorage {
  using Element = cute::half_t;
  static constexpr int kBlockM = PrefillConfig<kHeadDim>::kBlockM;
  static constexpr int kBlockN = PrefillConfig<kHeadDim>::kBlockN;
  static constexpr int kVtPad = PrefillConfig<kHeadDim>::kVtPad;
  static constexpr int kSPad = PrefillConfig<kHeadDim>::kSPad;
  Element sQ[kBlockM * kHeadDim];
  Element sK[kBlockN * kHeadDim];
  Element sVt[kHeadDim * (kBlockN + kVtPad)];
  float sS[kBlockM * (kBlockN + kSPad)];
  Element sP[kBlockM * (kBlockN + kSPad)];
  float row_max[kBlockM];
  float row_sum[kBlockM];
  float old_scale[kBlockM];
};

template <typename Params, uint32_t kHeadDim, flashinfer::MaskMode MASK_MODE>
__global__ __launch_bounds__(PrefillConfig<kHeadDim>::kThreads)
void SinglePrefillWithKVCacheKernel(const __grid_constant__ Params params) {
  using Element = cute::half_t;
  using Accum = float;

  constexpr uint32_t kBlockM = PrefillConfig<kHeadDim>::kBlockM;
  constexpr uint32_t kBlockN = PrefillConfig<kHeadDim>::kBlockN;
  constexpr uint32_t kThreads = PrefillConfig<kHeadDim>::kThreads;
  constexpr uint32_t kVtPad = PrefillConfig<kHeadDim>::kVtPad;
  constexpr uint32_t kSPad = PrefillConfig<kHeadDim>::kSPad;
  using IntHD = Int<(int)kHeadDim>;

  const uint32_t q0 = blockIdx.x * kBlockM;
  const uint32_t query_head = blockIdx.y;
  const uint32_t num_qo_heads = params.num_qo_heads;
  const uint32_t num_kv_heads = params.num_kv_heads;
  const uint32_t group_size = num_qo_heads / num_kv_heads;
  const uint32_t kv_head = query_head / group_size;
  const uint32_t tid = threadIdx.x;

  const uint32_t qo_len = params.qo_len;
  const uint32_t kv_len = params.kv_len;
  const int32_t window_left = params.window_left;
  // FlashInfer scales logits by sm_scale * log2(e) and runs softmax in
  // base 2 (exp2 is faster than exp on the GPU). We mirror that here so
  // the LSE we write matches FlashInfer's convention exactly.
  const float scale_log2 = params.sm_scale * kLog2E;
  // Causal bound: query q attends to keys [0, q + (kv_len - qo_len)].
  const int causal_offset = int(kv_len) - int(qo_len);

  extern __shared__ char smem_raw[];
  auto& smem = *reinterpret_cast<PrefillSharedStorage<kHeadDim>*>(smem_raw);

  // FlashInfer stores half*; CuTe operates on cute::half_t. Both are
  // 16-bit trivially-copyable types with identical bit layout, so the
  // reinterpret_cast is safe and bit-exact.
  auto* q_ptr = reinterpret_cast<const Element*>(params.q);
  auto* k_ptr = reinterpret_cast<const Element*>(params.k);
  auto* v_ptr = reinterpret_cast<const Element*>(params.v);
  auto* o_ptr = reinterpret_cast<Element*>(params.o);

  // Build NHD global layouts from the element strides carried in params.
  // Head_dim is the contiguous dimension and is made static.
  auto q_layout = make_layout(
      make_shape(int(qo_len), int(num_qo_heads), IntHD{}),
      make_stride(int(params.q_stride_n), int(params.q_stride_h), Int<1>{}));
  auto kv_layout = make_layout(
      make_shape(int(kv_len), int(num_kv_heads), IntHD{}),
      make_stride(int(params.k_stride_n), int(params.k_stride_h), Int<1>{}));

  Tensor mQ = make_tensor(make_gmem_ptr(q_ptr), q_layout);
  Tensor mK = make_tensor(make_gmem_ptr(k_ptr), kv_layout);
  Tensor mV = make_tensor(make_gmem_ptr(v_ptr), kv_layout);
  Tensor mO = make_tensor(make_gmem_ptr(o_ptr), q_layout);

  Tensor sQ = make_tensor(
      make_smem_ptr(smem.sQ),
      make_layout(make_shape(Int<(int)kBlockM>{}, IntHD{}),
                  make_stride(IntHD{}, Int<1>{})));
  Tensor sK = make_tensor(
      make_smem_ptr(smem.sK),
      make_layout(make_shape(Int<(int)kBlockN>{}, IntHD{}),
                  make_stride(IntHD{}, Int<1>{})));
  // V is transposed to (head_dim, BLOCK_N) so P @ V^T reuses the same
  // "TN" mma contract (both operands K-major, K = BLOCK_N here).
  Tensor sVt = make_tensor(
      make_smem_ptr(smem.sVt),
      make_layout(make_shape(IntHD{}, Int<(int)kBlockN>{}),
                  make_stride(Int<(int)(kBlockN + kVtPad)>{}, Int<1>{})));
  Tensor sS = make_tensor(
      make_smem_ptr(smem.sS),
      make_layout(make_shape(Int<(int)kBlockM>{}, Int<(int)kBlockN>{}),
                  make_stride(Int<(int)(kBlockN + kSPad)>{}, Int<1>{})));
  Tensor sP = make_tensor(
      make_smem_ptr(smem.sP),
      make_layout(make_shape(Int<(int)kBlockM>{}, Int<(int)kBlockN>{}),
                  make_stride(Int<(int)(kBlockN + kSPad)>{}, Int<1>{})));

  // TiledMma built from SM80 mma.sync atoms: AtomLayout (4,2,1) tiles the
  // 16x8x16 atom to a 64x16 register-resident C footprint per warpgroup.
  using MmaAtom = MMA_Atom<SM80_16x8x16_F32F16F16F32_TN>;
  using TiledMma = decltype(make_tiled_mma(MmaAtom{}, Layout<Shape<_4, _2, _1>>{}));
  TiledMma tiled_mma;
  ThrMMA thr_mma = tiled_mma.get_slice(tid);

  // Shared->register loads go through the ldmatrix copy atom (one 8x8 or
  // 4x8 chunk per instruction). Q, K, P, V^t are all K-major, so a single
  // non-transposing "_N" atom works for every operand.
  using S2RCopyAtomA = Copy_Atom<SM75_U32x4_LDSM_N, Element>;
  using S2RCopyAtomB = Copy_Atom<SM75_U32x2_LDSM_N, Element>;
  TiledCopy s2r_copy_a = make_tiled_copy_A(S2RCopyAtomA{}, tiled_mma);
  ThrCopy s2r_thr_a = s2r_copy_a.get_slice(tid);
  TiledCopy s2r_copy_b = make_tiled_copy_B(S2RCopyAtomB{}, tiled_mma);
  ThrCopy s2r_thr_b = s2r_copy_b.get_slice(tid);

  // Coordinate tensors: tCcO(i)/tCcS(i) give the logical (row,col) that
  // register element i of a same-shaped C fragment corresponds to.
  Tensor cO = make_identity_tensor(Shape<Int<(int)kBlockM>, IntHD>{});
  Tensor tCcO = thr_mma.partition_C(cO);
  Tensor cS = make_identity_tensor(Shape<Int<(int)kBlockM>, Int<(int)kBlockN>>{});
  Tensor tCcS = thr_mma.partition_C(cS);

  // Load this CTA's Q tile once; it stays resident for the whole KV loop.
  for (int lin = tid; lin < int(kBlockM * kHeadDim); lin += int(kThreads)) {
    const int row = lin / int(kHeadDim);
    const int d = lin - row * int(kHeadDim);
    const int qpos = int(q0) + row;
    sQ(row, d) = (qpos < int(qo_len)) ? mQ(qpos, query_head, d) : Element(0.0f);
  }
  __syncthreads();

  Tensor tCrQ = thr_mma.partition_fragment_A(sQ);
  Tensor tXsQ = s2r_thr_a.partition_S(sQ);
  Tensor tXrQ = s2r_thr_a.retile_D(tCrQ);
  copy(s2r_copy_a, tXsQ, tXrQ);

  Tensor tCrO =
      partition_fragment_C(tiled_mma, Shape<Int<(int)kBlockM>, IntHD>{});
  clear(tCrO);
  for (int r = int(tid); r < int(kBlockM); r += int(kThreads)) {
    smem.row_max[r] = -INFINITY;
    smem.row_sum[r] = 0.0f;
  }
  __syncthreads();

  // Under causal masking the last query row in this CTA bounds the kv range.
  const int key_limit =
      (MASK_MODE == flashinfer::MaskMode::kCausal)
          ? min(int(kv_len), int(q0) + int(kBlockM) + causal_offset)
          : int(kv_len);
  const int num_kv_tiles = (key_limit + int(kBlockN) - 1) / int(kBlockN);

  for (int t = 0; t < num_kv_tiles; ++t) {
    const int kv_tile_start = t * int(kBlockN);
    const int valid_n = min(int(kBlockN), int(kv_len) - kv_tile_start);

    for (int lin = int(tid); lin < int(kBlockN * kHeadDim);
         lin += int(kThreads)) {
      const int n = lin / int(kHeadDim);
      const int d = lin - n * int(kHeadDim);
      const int kpos = kv_tile_start + n;
      const bool in_range = n < valid_n;
      sK(n, d) = in_range ? mK(kpos, kv_head, d) : Element(0.0f);
      sVt(d, n) = in_range ? mV(kpos, kv_head, d) : Element(0.0f);
    }
    __syncthreads();

    // S = scale * Q @ K^T, entirely on tensor cores.
    Tensor tCrK = thr_mma.partition_fragment_B(sK);
    Tensor tXsK = s2r_thr_b.partition_S(sK);
    Tensor tXrK = s2r_thr_b.retile_D(tCrK);
    copy(s2r_copy_b, tXsK, tXrK);
    Tensor tCrS = partition_fragment_C(
        tiled_mma, Shape<Int<(int)kBlockM>, Int<(int)kBlockN>>{});
    clear(tCrS);
    gemm(tiled_mma, tCrQ, tCrK, tCrS);

    // Scatter the score fragment into a plain [row][col] shared tile,
    // applying mask and out-of-range padding as -inf.
    Tensor tCsS = thr_mma.partition_C(sS);
    CUTE_UNROLL
    for (int i = 0; i < size(tCrS); ++i) {
      const int row = get<0>(tCcS(i));
      const int col = get<1>(tCcS(i));
      const int qpos = int(q0) + row;
      const int kpos = kv_tile_start + col;
      bool valid = col < valid_n && qpos < int(qo_len) && kpos < int(kv_len);
      if constexpr (MASK_MODE == flashinfer::MaskMode::kCausal) {
        valid = valid && (kpos <= qpos + causal_offset);
      }
      if (window_left >= 0) {
        valid = valid &&
                (kpos + int(qo_len) + window_left >= int(kv_len) + qpos);
      }
      tCsS(i) = valid ? tCrS(i) * scale_log2 : -INFINITY;
    }
    __syncthreads();

    // Online softmax: 4 consecutive threads cooperatively reduce one row
    // (kThreads / 4 == kBlockM, so every row gets exactly one quad).
    {
      const int lane = int(tid) & 3;
      const int row = int(tid) >> 2;
      float local_max = -INFINITY;
      for (int c = lane; c < int(kBlockN); c += 4)
        local_max = fmaxf(local_max, sS(row, c));
      for (int off = 1; off < 4; off <<= 1)
        local_max =
            fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off, 4));

      const float old_max = smem.row_max[row];
      const float new_max = fmaxf(old_max, local_max);
      const float old_scale = exp2f(old_max - new_max);

      float local_sum = 0.0f;
      for (int c = lane; c < int(kBlockN); c += 4) {
        const float s = sS(row, c);
        const float p = (s == -INFINITY) ? 0.0f : exp2f(s - new_max);
        sP(row, c) = Element(p);
        local_sum += p;
      }
      for (int off = 1; off < 4; off <<= 1)
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off, 4);

      if (lane == 0) {
        smem.old_scale[row] = old_scale;
        smem.row_sum[row] = old_scale * smem.row_sum[row] + local_sum;
        smem.row_max[row] = new_max;
      }
    }
    __syncthreads();

    // O_delta = P @ V^T, again on tensor cores; same TN contract as above.
    Tensor tCrP = thr_mma.partition_fragment_A(sP);
    Tensor tXsP = s2r_thr_a.partition_S(sP);
    Tensor tXrP = s2r_thr_a.retile_D(tCrP);
    copy(s2r_copy_a, tXsP, tXrP);
    Tensor tCrVt = thr_mma.partition_fragment_B(sVt);
    Tensor tXsVt = s2r_thr_b.partition_S(sVt);
    Tensor tXrVt = s2r_thr_b.retile_D(tCrVt);
    copy(s2r_copy_b, tXsVt, tXrVt);
    Tensor tCrDelta = partition_fragment_C(
        tiled_mma, Shape<Int<(int)kBlockM>, IntHD>{});
    clear(tCrDelta);
    gemm(tiled_mma, tCrP, tXrVt, tCrDelta);

    CUTE_UNROLL
    for (int i = 0; i < size(tCrO); ++i) {
      const int row = get<0>(tCcO(i));
      tCrO(i) = tCrO(i) * smem.old_scale[row] + tCrDelta(i);
    }
    __syncthreads();  // sK/sVt/sS/sP are about to be overwritten
  }

  // Finalize: divide by the denominator and write back to gmem. Also write
  // LSE in FlashInfer's base-2 convention (log2(d) + m) when requested.
  Tensor tCrO_half = make_fragment_like<Element>(tCrO);
  CUTE_UNROLL
  for (int i = 0; i < size(tCrO); ++i) {
    const int row = get<0>(tCcO(i));
    const float denom = smem.row_sum[row];
    tCrO_half(i) = Element(denom > 0.0f ? tCrO(i) / denom : 0.0f);
  }

  Element* gO_ptr =
      o_ptr + (size_t(q0) * num_qo_heads + query_head) * kHeadDim;
  auto gO_layout =
      make_layout(make_shape(Int<(int)kBlockM>{}, IntHD{}),
                  make_stride(int(num_qo_heads * kHeadDim), Int<1>{}));
  Tensor gO_tile = make_tensor(make_gmem_ptr(gO_ptr), gO_layout);
  Tensor tCgO = thr_mma.partition_C(gO_tile);
  CUTE_UNROLL
  for (int i = 0; i < size(tCrO); ++i) {
    const int row = get<0>(tCcO(i));
    const int qpos = int(q0) + row;
    if (qpos < int(qo_len)) tCgO(i) = tCrO_half(i);
  }

  if (params.lse != nullptr) {
    // One thread per CTA row writes the LSE for that (qpos, query_head).
    for (int r = int(tid); r < int(kBlockM); r += int(kThreads)) {
      const int qpos = int(q0) + r;
      if (qpos < int(qo_len)) {
        const float d = smem.row_sum[r];
        const float m = smem.row_max[r];
        const float lse_val = (d > 0.0f) ? (m + log2f(d)) : -INFINITY;
        params.lse[size_t(qpos) * num_qo_heads + query_head] = lse_val;
      }
    }
  }
}

// Public dispatch entry point: drop-in replacement for
// flashinfer::SinglePrefillWithKVCacheDispatched. Same template parameters,
// same function signature, same params struct.
template <uint32_t HEAD_DIM_QK, uint32_t HEAD_DIM_VO,
          flashinfer::PosEncodingMode POS_ENCODING_MODE,
          bool USE_FP16_QK_REDUCTION, flashinfer::MaskMode MASK_MODE,
          typename AttentionVariant, typename Params>
cudaError_t SinglePrefillWithKVCacheDispatched(Params params,
                                               typename Params::DTypeO* tmp,
                                               cudaStream_t stream) {
  static_assert(HEAD_DIM_QK == HEAD_DIM_VO,
                "cute_dispatch: this kernel requires HEAD_DIM_QK == "
                "HEAD_DIM_VO (no separate QK/VO head dims)");
  static_assert(HEAD_DIM_QK == 64 || HEAD_DIM_QK == 128 || HEAD_DIM_QK == 256,
                "cute_dispatch: head_dim must be 64, 128 or 256");
  static_assert(POS_ENCODING_MODE == flashinfer::PosEncodingMode::kNone,
                "cute_dispatch: only PosEncodingMode::kNone is implemented");
  static_assert(std::is_same<typename Params::DTypeQ, half>::value &&
                    std::is_same<typename Params::DTypeKV, half>::value &&
                    std::is_same<typename Params::DTypeO, half>::value,
                "cute_dispatch: only FP16 (half) Q/K/V/O are supported");
  static_assert(MASK_MODE == flashinfer::MaskMode::kCausal ||
                    MASK_MODE == flashinfer::MaskMode::kNone,
                "cute_dispatch: only kCausal/kNone mask modes are supported");
  // USE_FP16_QK_REDUCTION is accepted for API compatibility but ignored:
  // we always accumulate QK^T in FP32, which is strictly more accurate.
  (void)USE_FP16_QK_REDUCTION;
  // The split-kv `tmp` path is not implemented; the parameter is accepted
  // for API compatibility.
  (void)tmp;

  if (MASK_MODE == flashinfer::MaskMode::kCausal && params.kv_len < params.qo_len) {
    std::fprintf(stderr,
                 "cute_dispatch: under MaskMode::kCausal, kv_len (%u) must be "
                 ">= qo_len (%u)\n",
                 params.kv_len, params.qo_len);
    return cudaErrorInvalidValue;
  }
  if (params.num_qo_heads % params.num_kv_heads != 0) {
    std::fprintf(stderr,
                 "cute_dispatch: num_qo_heads (%u) must be divisible by "
                 "num_kv_heads (%u)\n",
                 params.num_qo_heads, params.num_kv_heads);
    return cudaErrorInvalidValue;
  }

  constexpr int kHeadDim = int(HEAD_DIM_QK);
  constexpr int kThreads = PrefillConfig<kHeadDim>::kThreads;
  constexpr int kBlockM = PrefillConfig<kHeadDim>::kBlockM;
  auto kernel = SinglePrefillWithKVCacheKernel<Params, HEAD_DIM_QK, MASK_MODE>;
  const size_t smem_bytes = sizeof(PrefillSharedStorage<kHeadDim>);

  // The kernel uses more than 48 KB of dynamic shared memory; raise the
  // per-function ceiling once (idempotent across launches).
  static bool attribute_set = false;
  if (!attribute_set) {
    cudaError_t err = cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem_bytes));
    if (err != cudaSuccess) return err;
    attribute_set = true;
  }

  // One CTA per (kBlockM query-position tile, query head). Each CTA walks
  // the full kv range for its query-head slice; group_size only selects
  // which kv_head each query_head reads from.
  const dim3 grid((params.qo_len + kBlockM - 1) / kBlockM, params.num_qo_heads);
  kernel<<<grid, kThreads, smem_bytes, stream>>>(params);
  return cudaGetLastError();
}

}  // namespace cute_dispatch

#endif  // CUTE_SINGLE_PREFILL_CUH_
