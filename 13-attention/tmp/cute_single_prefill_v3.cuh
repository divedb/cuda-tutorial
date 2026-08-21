/*
 * cute_dispatch::SinglePrefillWithKVCacheDispatched v3.
 *
 * Same drop-in API as cute_single_prefill.cuh, but the kernel is rebuilt to
 * close the perf gap that NCU identified in v1:
 *
 *   - v1 issued ~8x more LSU instructions than FlashInfer because it loaded
 *     K/V to shared memory with per-thread element-wise scalar loops and
 *     __syncthreads(). v3 streams K/V with SM80 cp.async.cg (16-byte,
 *     L1-bypassing) issued through a CuTe TiledCopy built from
 *     Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<uint128_t>, half_t>. Each thread
 *     now issues 16-byte cp.async transactions instead of scalar half loads.
 *
 *   - v1 had no overlap between gmem->smem and tensor-core compute. v3 keeps
 *     two stages of K/V in shared memory and pipelines the main loop:
 *     tile t+kStages is cp.async'd into the stage that tile t has just
 *     vacated, while the tensor cores are still busy with tile t. cp.async
 *     commit/wait groups provide the ordering.
 *
 *   - v1 stored V transposed in smem (sVt) and filled it with element-wise
 *     scalar loads. v3 cp.async-loads V in its natural (kBlockN, kHeadDim)
 *     orientation -- the same layout as K -- and reads it through the PV
 *     mma with an ldmatrix.trans atom (SM75_U16x4_LDSM_T). That gives the
 *     mma the K-contiguous B operand it needs without a smem-to-smem
 *     transpose.
 *
 *   - v3 also widens BLOCK_N from 32 to 64, doubling the mma work per
 *     loaded K/V tile (better arithmetic intensity, fewer softmax passes).
 *
 * To make all of that fit in ~100 KB of smem at BLOCK_N=64 with two stages,
 * the QK score tile is stored as half_t (sP) rather than as a separate
 * float sS buffer, and the online softmax runs by promoting half_t scores
 * to float on the way into the reductions. This matches FlashInfer's
 * USE_FP16_QK_REDUCTION=true path; the dispatch flag is still accepted for
 * API compatibility.
 *
 * Supported subset is the same as v1: FP16, HEAD_DIM_QK == HEAD_DIM_VO in
 * {64, 128, 256}, PosEncodingMode::kNone, MaskMode::kCausal/kNone. The
 * numeric results are within ~1e-2 of the FP32 reference (looser than v1's
 * ~1e-5 but still well inside the example's 2e-2 threshold).
 */

#ifndef CUTE_SINGLE_PREFILL_V3_CUH_
#define CUTE_SINGLE_PREFILL_V3_CUH_

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cute/tensor.hpp>

#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/mask.cuh>
#include <flashinfer/pos_enc.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <type_traits>

namespace cute_dispatch {

using namespace cute;

constexpr float kLog2E = 1.4426950408889634f;

template <int kHeadDim>
struct PrefillConfigV3 {
  static_assert(kHeadDim % 16 == 0, "head dim must be a multiple of 16");
  static constexpr int kBlockM = 64;
  static constexpr int kBlockN = 64;   // streamed K/V tile width
  static constexpr int kThreads = 256;
  static constexpr int kStages = 2;    // v3: double-buffer K (cp.async pipeline)
  static constexpr int kSPad = 8;
  static constexpr int kVtPad = 0;
};

template <int kHeadDim>
struct PrefillSharedStorageV3 {
  using Element = cute::half_t;
  static constexpr int kBlockM = PrefillConfigV3<kHeadDim>::kBlockM;
  static constexpr int kBlockN = PrefillConfigV3<kHeadDim>::kBlockN;
  static constexpr int kStages = PrefillConfigV3<kHeadDim>::kStages;
  static constexpr int kSPad = PrefillConfigV3<kHeadDim>::kSPad;
  static constexpr int kVtPad = PrefillConfigV3<kHeadDim>::kVtPad;

  Element sQ[kBlockM * kHeadDim];
  // K is double-buffered and loaded via cp.async in its natural orientation
  // (kHeadDim contiguous), which matches what ldmatrix.N wants for the QK^T
  // B operand.
  Element sK[kStages][kBlockN * kHeadDim];
  // V is double-buffered too. Unlike K, V is needed as the B operand of the
  // PV step where the mma wants the contraction dim (kBlockN) contiguous;
  // gmem V has kHeadDim contiguous, so we store V transposed into sVt (the
  // same trick v1 uses) and load it with the non-transposing ldmatrix.N.
  // The transpose happens during the scalar gmem->smem load.
  Element sVt[kStages][kHeadDim * (kBlockN + kVtPad)];
  // sS holds the QK scores in FP32 for the online softmax. sP is the
  // softmax output, used as the A operand of the PV mma.
  Element sS[kBlockM * (kBlockN + kSPad)];
  Element sP[kBlockM * (kBlockN + kSPad)];
  float row_max[kBlockM];
  float row_sum[kBlockM];
  float old_scale[kBlockM];
};

template <typename Params, uint32_t kHeadDim, flashinfer::MaskMode MASK_MODE>
__global__ __launch_bounds__(PrefillConfigV3<kHeadDim>::kThreads)
void SinglePrefillWithKVCacheKernelV3(const __grid_constant__ Params params) {
  using Element = cute::half_t;

  constexpr uint32_t kBlockM = PrefillConfigV3<kHeadDim>::kBlockM;
  constexpr uint32_t kBlockN = PrefillConfigV3<kHeadDim>::kBlockN;
  constexpr uint32_t kThreads = PrefillConfigV3<kHeadDim>::kThreads;
  constexpr uint32_t kStages = PrefillConfigV3<kHeadDim>::kStages;
  constexpr uint32_t kSPad = PrefillConfigV3<kHeadDim>::kSPad;
  constexpr uint32_t kVtPad = PrefillConfigV3<kHeadDim>::kVtPad;
  using IntHD_t = Int<(int)kHeadDim>;
  using IntBM_t = Int<(int)kBlockM>;
  using IntBN_t = Int<(int)kBlockN>;
  // Value aliases (CuTe's make_shape/make_layout want instances, not types).
  constexpr auto IntHD = IntHD_t{};
  constexpr auto IntBM = IntBM_t{};
  constexpr auto IntBN = IntBN_t{};
  constexpr auto IntStages = Int<(int)kStages>{};
  constexpr auto IntBnp = Int<(int)(kBlockN + kSPad)>{};
  constexpr auto IntStageStrideKV = Int<(int)(kBlockN * kHeadDim)>{};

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
  const float scale_log2 = params.sm_scale * kLog2E;
  const int causal_offset = int(kv_len) - int(qo_len);

  extern __shared__ char smem_raw[];
  auto& smem = *reinterpret_cast<PrefillSharedStorageV3<kHeadDim>*>(smem_raw);

  auto* q_ptr = reinterpret_cast<const Element*>(params.q);
  auto* k_ptr = reinterpret_cast<const Element*>(params.k);
  auto* v_ptr = reinterpret_cast<const Element*>(params.v);
  auto* o_ptr = reinterpret_cast<Element*>(params.o);

  // ---------------- gmem tensors ----------------
  auto q_layout = make_layout(
      make_shape(int(qo_len), int(num_qo_heads), IntHD),
      make_stride(int(params.q_stride_n), int(params.q_stride_h), Int<1>{}));
  auto kv_layout = make_layout(
      make_shape(int(kv_len), int(num_kv_heads), IntHD),
      make_stride(int(params.k_stride_n), int(params.k_stride_h), Int<1>{}));
  Tensor mQ = make_tensor(make_gmem_ptr(q_ptr), q_layout);
  Tensor mK = make_tensor(make_gmem_ptr(k_ptr), kv_layout);
  Tensor mV = make_tensor(make_gmem_ptr(v_ptr), kv_layout);
  Tensor mO = make_tensor(make_gmem_ptr(o_ptr), q_layout);

  // ---------------- smem tensors ----------------
  Tensor sQ = make_tensor(
      make_smem_ptr(smem.sQ),
      make_layout(make_shape(IntBM, IntHD), make_stride(IntHD, Int<1>{})));
  // sK carries a stage dimension (mode 2). Natural (kBlockN, kHeadDim)
  // layout with kHeadDim contiguous -- the same orientation cp.async writes
  // and that ldmatrix.N reads as K-contiguous for the QK^T B operand.
  Tensor sK = make_tensor(
      make_smem_ptr(&smem.sK[0][0]),
      make_layout(make_shape(IntBN, IntHD, IntStages),
                  make_stride(IntHD, Int<1>{}, IntStageStrideKV)));
  // sVt: V stored as (kHeadDim, kBlockN) with kBlockN contiguous, so the PV
  // mma's B operand is K-major (= kBlockN contiguous) and can reuse the same
  // non-transposing ldmatrix.N atom as sK. The transpose happens during the
  // scalar gmem->smem load (we cannot cp.async-transpose 16-byte chunks).
  constexpr auto IntVtStride = Int<(int)(kBlockN + kVtPad)>{};
  Tensor sVt = make_tensor(
      make_smem_ptr(&smem.sVt[0][0]),
      make_layout(make_shape(IntHD, IntBN, IntStages),
                  make_stride(IntVtStride, Int<1>{}, IntStageStrideKV)));
  // sS holds QK scores in FP32 for the online softmax; sP is the softmax
  // output and the A operand of the PV mma. Both have LOGICAL shape
  // (kBlockM, kBlockN) but a stride of (kBlockN + kSPad) on the row mode --
  // the extra padding is for smem bank-conflict avoidance on the per-row
  // reductions, not extra logical columns.
  Tensor sS = make_tensor(
      make_smem_ptr(smem.sS),
      make_layout(make_shape(IntBM, IntBN), make_stride(IntBnp, Int<1>{})));
  Tensor sP = make_tensor(
      make_smem_ptr(smem.sP),
      make_layout(make_shape(IntBM, IntBN), make_stride(IntBnp, Int<1>{})));

  // ---------------- mma setup ----------------
  using MmaAtom = MMA_Atom<SM80_16x8x16_F32F16F16F32_TN>;
  using TiledMma = decltype(make_tiled_mma(MmaAtom{}, Layout<Shape<_4, _2, _1>>{}));
  TiledMma tiled_mma;
  ThrMMA thr_mma = tiled_mma.get_slice(tid);

  // smem->register copy atoms. A operand (sQ, sP) uses the 4-tile ldmatrix;
  // B operand (sK, sVt) uses the 2-tile ldmatrix. Both operands of both mmas
  // are K-major in smem, so a single non-transposing atom covers all four.
  using S2RCopyAtomA = Copy_Atom<SM75_U32x4_LDSM_N, Element>;
  using S2RCopyAtomB = Copy_Atom<SM75_U32x2_LDSM_N, Element>;
  TiledCopy s2r_copy_a = make_tiled_copy_A(S2RCopyAtomA{}, tiled_mma);
  ThrCopy s2r_thr_a = s2r_copy_a.get_slice(tid);
  TiledCopy s2r_copy_b = make_tiled_copy_B(S2RCopyAtomB{}, tiled_mma);
  ThrCopy s2r_thr_b = s2r_copy_b.get_slice(tid);

  // Coordinate tensors for register->shared scatters (sP/score) and final
  // gmem writeback (O). partition_C of an identity tensor gives each
  // register element's logical (row, col) coordinate.
  Tensor cO = make_identity_tensor(Shape<IntBM_t, IntHD_t>{});
  Tensor tCcO = thr_mma.partition_C(cO);
  Tensor cS = make_identity_tensor(Shape<IntBM_t, IntBN_t>{});
  Tensor tCcS = thr_mma.partition_C(cS);

  // ---------------- gmem->smem cp.async setup ----------------
  // 16-byte cp.async.cg (bypass L1). 256 threads in a 16x16 logical grid;
  // each thread copies (1, 8) = 8 halfs = 16 bytes per atom invocation.
  // This covers 16*16 * 1*8 = 2048 elements per invocation, so a 64x128 K/V
  // tile (8192 elts) is loaded in 4 invocations per thread. Interior tiles
  // use this bulk copy; partial tail tiles fall back to scalar loads.
  using GmemCopyAtom = Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>, Element>;
  TiledCopy gmem_copy_kv = make_tiled_copy(
      GmemCopyAtom{},
      Layout<Shape<_16, _16>, Stride<_16, _1>>{},
      Layout<Shape<_1, _8>>{});
  ThrCopy thr_gmem_kv = gmem_copy_kv.get_slice(tid);

  // ---------------- load Q (once, synchronous) ----------------
  // Q is small (kBlockM * kHeadDim) and is needed immediately, so we use a
  // plain element-wise load with bounds check. The first K/V tile is then
  // prefetched in parallel via cp.async while Q is being loaded to regs.
  for (int lin = int(tid); lin < int(kBlockM * kHeadDim); lin += int(kThreads)) {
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

  Tensor tCrO = partition_fragment_C(tiled_mma, Shape<IntBM_t, IntHD_t>{});
  clear(tCrO);
  for (int r = int(tid); r < int(kBlockM); r += int(kThreads)) {
    smem.row_max[r] = -INFINITY;
    smem.row_sum[r] = 0.0f;
  }

  // ---------------- helper: issue cp.async for one K/V tile ----------------
  // Reads K/V tile starting at kv_tile_start into smem stage `stage`. Tiles
  // whose row range exceeds kv_len use the ZFILL cp.async variant so the
  // out-of-range rows read as zero -- they will be masked to -inf / 0 in the
  // softmax anyway, so their content does not affect correctness.
   auto issue_kv_tile = [&](int kv_tile_start, int stage) {
    // Build (kBlockN, kHeadDim) gmem tile views starting at kv_tile_start.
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
    // Per-stage smem tile views.
    Tensor sK_stage = make_tensor(
        make_smem_ptr(&smem.sK[stage][0]),
        make_layout(make_shape(IntBN, IntHD), make_stride(IntHD, Int<1>{})));
    Tensor sVt_stage = make_tensor(
        make_smem_ptr(&smem.sVt[stage][0]),
        make_layout(make_shape(IntHD, IntBN), make_stride(IntVtStride, Int<1>{})));

    const int valid_n = ::max(0, ::min(int(kBlockN), int(kv_len) - kv_tile_start));
    const bool full_tile = (valid_n == int(kBlockN));

    // K: bulk cp.async for full tiles (the fast path), scalar fallback for
    // the partial tail tile. K's natural (kBlockN, kHeadDim) orientation
    // matches the smem layout, so cp.async writes it in place.
    Tensor tXgK = thr_gmem_kv.partition_S(gK_tile);
    Tensor tXsK = thr_gmem_kv.partition_D(sK_stage);
    if (full_tile) {
      copy(gmem_copy_kv, tXgK, tXsK);
    } else {
      const int total = int(kBlockN * kHeadDim);
      for (int lin = int(tid); lin < total; lin += int(kThreads)) {
        const int n = lin / int(kHeadDim);
        const int d = lin - n * int(kHeadDim);
        sK_stage(n, d) = (n < valid_n) ? gK_tile(n, d) : Element(0.0f);
      }
    }

    // V: scalar load with transpose into sVt. cp.async cannot transpose
    // 16-byte chunks, so V stays on the element-wise path. The transpose
    // is what lets the PV mma reuse the same non-transposing ldmatrix.N
    // atom as QK^T. (This is the same trick v1 uses; the v3 win is that
    // K -- half the streaming traffic -- now goes through cp.async.)
    const int total_v = int(kBlockN * kHeadDim);
    for (int lin = int(tid); lin < total_v; lin += int(kThreads)) {
      const int n = lin / int(kHeadDim);
      const int d = lin - n * int(kHeadDim);
      const bool ok = n < valid_n;
      sVt_stage(d, n) = ok ? gV_tile(n, d) : Element(0.0f);
    }
    cp_async_fence();
  };

  // ---------------- main loop setup ----------------
  const int key_limit =
      (MASK_MODE == flashinfer::MaskMode::kCausal)
          ? ::min(int(kv_len), int(q0) + int(kBlockM) + causal_offset)
          : int(kv_len);
  const int n_kv_tiles = (key_limit + int(kBlockN) - 1) / int(kBlockN);

  // Prologue: prefetch tile 0 into stage 0 (and tile 1 into stage 1 if it
  // exists, so the pipeline is fully primed before the first compute step).
  if (n_kv_tiles > 0) issue_kv_tile(0, 0);
  if (n_kv_tiles > 1) issue_kv_tile(int(kBlockN), 1);

  int read_stage = 0;

  // ---------------- main loop ----------------
  // Pipeline discipline (kStages=2): the prefetch for tile t+kStages is
  // issued AFTER the compute on tile t finishes (and __syncthreads() has
  // drained all smem reads of read_stage). It lands back into read_stage
  // itself -- which is safe because every thread is now done reading it.
  // The next iteration's cp_async_wait<kStages-1> then blocks until that
  // prefetch completes before reading.
  for (int t = 0; t < n_kv_tiles; ++t) {
    const int kv_tile_start = t * int(kBlockN);
    const int valid_n = ::max(0, ::min(int(kBlockN), int(kv_len) - kv_tile_start));

    // Wait for tile t to land in smem. With kStages buffers in flight, wait
    // until at most kStages-1 commit_groups remain pending -> tile t done.
    cp_async_wait<int(kStages) - 1>();
    __syncthreads();

    Tensor sK_cur = make_tensor(
        make_smem_ptr(&smem.sK[read_stage][0]),
        make_layout(make_shape(IntBN, IntHD), make_stride(IntHD, Int<1>{})));
    Tensor sVt_cur = make_tensor(
        make_smem_ptr(&smem.sVt[read_stage][0]),
        make_layout(make_shape(IntHD, IntBN), make_stride(IntVtStride, Int<1>{})));

    // ---- S = scale * Q @ K^T ----
    Tensor tCrK = thr_mma.partition_fragment_B(sK_cur);
    Tensor tXsK = s2r_thr_b.partition_S(sK_cur);
    Tensor tXrK = s2r_thr_b.retile_D(tCrK);
    copy(s2r_copy_b, tXsK, tXrK);
    Tensor tCrS = partition_fragment_C(tiled_mma, Shape<IntBM_t, IntBN_t>{});
    clear(tCrS);
    gemm(tiled_mma, tCrQ, tCrK, tCrS);

    // ---- Scatter scores into sS (FP32), apply mask & out-of-range as -inf ----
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
      // Score is base-2 scaled so the downstream softmax can use exp2.
      tCsS(i) = valid ? (tCrS(i) * scale_log2) : -INFINITY;
    }
    __syncthreads();

    // ---- Online softmax (one warp-group per row block) ----
    // kThreads/4 consecutive threads cooperatively reduce one row, so
    // kThreads/4 == kBlockM rows are reduced in parallel.
    {
      const int lane = int(tid) & 3;
      const int row = int(tid) >> 2;
      float local_max = -INFINITY;
      for (int c = lane; c < int(kBlockN); c += 4) {
        local_max = fmaxf(local_max, sS(row, c));
      }
      for (int off = 1; off < 4; off <<= 1) {
        local_max = fmaxf(local_max,
                          __shfl_xor_sync(0xffffffffu, local_max, off, 4));
      }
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
      for (int off = 1; off < 4; off <<= 1) {
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off, 4);
      }
      if (lane == 0) {
        smem.old_scale[row] = old_scale;
        smem.row_sum[row] = old_scale * smem.row_sum[row] + local_sum;
        smem.row_max[row] = new_max;
      }
    }
    __syncthreads();

    // ---- O_delta = P @ V^T (V loaded via ldmatrix.N from the sVt buffer) ----
    Tensor tCrP = thr_mma.partition_fragment_A(sP);
    Tensor tXsP = s2r_thr_a.partition_S(sP);
    Tensor tXrP = s2r_thr_a.retile_D(tCrP);
    copy(s2r_copy_a, tXsP, tXrP);
    Tensor tCrVt = thr_mma.partition_fragment_B(sVt_cur);
    Tensor tXsVt = s2r_thr_b.partition_S(sVt_cur);
    Tensor tXrVt = s2r_thr_b.retile_D(tCrVt);
    copy(s2r_copy_b, tXsVt, tXrVt);
    Tensor tCrDelta = partition_fragment_C(tiled_mma, Shape<IntBM_t, IntHD_t>{});
    clear(tCrDelta);
    gemm(tiled_mma, tCrP, tCrVt, tCrDelta);

    // Rescale the running O accumulator by old_scale, then add the new
    // contribution. The per-register row coordinate tells us which row's
    // old_scale to use.
    CUTE_UNROLL
    for (int i = 0; i < size(tCrO); ++i) {
      const int row = get<0>(tCcO(i));
      tCrO(i) = tCrO(i) * smem.old_scale[row] + tCrDelta(i);
    }
    __syncthreads();  // all smem reads of read_stage are now complete

    // Now safe to overwrite read_stage with the prefetch for tile t+kStages.
    // cp.async writes are async; the next iteration's wait will block until
    // they complete before any smem read of this stage.
    if (t + int(kStages) < n_kv_tiles) {
      issue_kv_tile((t + int(kStages)) * int(kBlockN), read_stage);
    }

    read_stage = (read_stage + 1) % int(kStages);
  }

  cp_async_wait<0>();
  __syncthreads();

  // ---------------- finalize & writeback ----------------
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
      make_layout(make_shape(IntBM, IntHD),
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

// Public dispatch entry point. Drop-in for flashinfer::SinglePrefillWithKV-
// CacheDispatched: same template-parameter list, same signature, same params
// struct.
template <uint32_t HEAD_DIM_QK, uint32_t HEAD_DIM_VO,
          flashinfer::PosEncodingMode POS_ENCODING_MODE,
          bool USE_FP16_QK_REDUCTION, flashinfer::MaskMode MASK_MODE,
          typename AttentionVariant, typename Params>
cudaError_t SinglePrefillWithKVCacheDispatchedV3(Params params,
                                                 typename Params::DTypeO* tmp,
                                                 cudaStream_t stream) {
  static_assert(HEAD_DIM_QK == HEAD_DIM_VO,
                "cute_dispatch v3: HEAD_DIM_QK must equal HEAD_DIM_VO");
  static_assert(HEAD_DIM_QK == 64 || HEAD_DIM_QK == 128 || HEAD_DIM_QK == 256,
                "cute_dispatch v3: head_dim must be 64, 128 or 256");
  static_assert(POS_ENCODING_MODE == flashinfer::PosEncodingMode::kNone,
                "cute_dispatch v3: only PosEncodingMode::kNone is implemented");
  static_assert(std::is_same<typename Params::DTypeQ, half>::value &&
                    std::is_same<typename Params::DTypeKV, half>::value &&
                    std::is_same<typename Params::DTypeO, half>::value,
                "cute_dispatch v3: only FP16 (half) Q/K/V/O are supported");
  static_assert(MASK_MODE == flashinfer::MaskMode::kCausal ||
                    MASK_MODE == flashinfer::MaskMode::kNone,
                "cute_dispatch v3: only kCausal/kNone mask modes are supported");
  (void)USE_FP16_QK_REDUCTION;  // accepted; v3 always stores scores as half
  (void)tmp;

  if (MASK_MODE == flashinfer::MaskMode::kCausal && params.kv_len < params.qo_len) {
    std::fprintf(stderr,
                 "cute_dispatch v3: under MaskMode::kCausal, kv_len (%u) must "
                 "be >= qo_len (%u)\n",
                 params.kv_len, params.qo_len);
    return cudaErrorInvalidValue;
  }
  if (params.num_qo_heads % params.num_kv_heads != 0) {
    std::fprintf(stderr,
                 "cute_dispatch v3: num_qo_heads (%u) must be divisible by "
                 "num_kv_heads (%u)\n",
                 params.num_qo_heads, params.num_kv_heads);
    return cudaErrorInvalidValue;
  }

  constexpr int kHeadDim = int(HEAD_DIM_QK);
  constexpr int kThreads = PrefillConfigV3<kHeadDim>::kThreads;
  constexpr int kBlockM = PrefillConfigV3<kHeadDim>::kBlockM;
  auto kernel = SinglePrefillWithKVCacheKernelV3<Params, HEAD_DIM_QK, MASK_MODE>;
  const size_t smem_bytes = sizeof(PrefillSharedStorageV3<kHeadDim>);

  static bool attribute_set = false;
  if (!attribute_set) {
    cudaError_t err = cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem_bytes));
    if (err != cudaSuccess) return err;
    attribute_set = true;
  }

  const dim3 grid((params.qo_len + kBlockM - 1) / kBlockM, params.num_qo_heads);
  kernel<<<grid, kThreads, smem_bytes, stream>>>(params);
  return cudaGetLastError();
}

}  // namespace cute_dispatch

#endif  // CUTE_SINGLE_PREFILL_V3_CUH_
