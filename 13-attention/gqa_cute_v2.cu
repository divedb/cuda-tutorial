/*
 * Grouped-query attention using CuTe tensor-core (SM80 mma.sync) primitives.
 *
 * Layout (NHD), matching gqa_flashinfer.cu for a direct comparison:
 *   Q   [sequence, query_heads, 128]
 *   K/V [sequence, kv_heads,    128]
 *   O   [sequence, query_heads, 128]
 *
 * Unlike gqa_cute.cu (one block per output row, FP32 CUDA-core dot products,
 * block-wide __syncthreads() reductions per key), this version is a real
 * FlashAttention-2-style kernel: one CTA computes a BLOCK_M x head_dim output
 * tile for one query head, streaming BLOCK_N-sized K/V tiles through shared
 * memory and running both S=QK^T and O+=PV on tensor cores via a CuTe
 * TiledMMA built from MMA_Atom<SM80_16x8x16_F32F16F16F32_TN>. Online softmax
 * (FlashAttention-2 recurrence) avoids materializing the S x S score matrix,
 * and causal tiles beyond the diagonal are skipped entirely.
 *
 * Two CuTe tricks keep the register/shared-memory bookkeeping simple without
 * hand-deriving the mma atom's per-thread value layout:
 *   - The mma "TN" contract wants both operands K-major (row-major with the
 *     reduction dimension contiguous). Q and K already are (head_dim is the
 *     contiguous gmem dimension); V is transposed into shared memory once
 *     per tile so P@V^T also fits the same TN contract as Q@K^T.
 *   - Every fragment producer/consumer round-trips through a plain row-major
 *     shared-memory tile (`copy(frag, thr_mma.partition_C(smem_tensor))`),
 *     so softmax and the online-softmax rescale operate on ordinary
 *     [row][col] shared memory instead of the mma atom's shuffled register
 *     layout. A `make_identity_tensor` + `partition_C` coordinate tensor
 *     tells each register-resident accumulator element which logical row it
 *     belongs to, which is all the O-accumulator rescale needs.
 */

#include "helpers.h"
#include "timing.h"

#include <cute/tensor.hpp>

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace cute;

using Element = cute::half_t;
using Accum = float;

constexpr int kHeadDim = 128;
constexpr int kBlockM = 32;   // query rows per CTA
constexpr int kBlockN = 16;   // key/value rows per streamed tile
constexpr int kThreads = 128; // 4 warps; TiledMMA AtomLayout = (2,2,1)
constexpr int kVtPad = 8;     // padding on sVt's contiguous (N) dimension
constexpr int kSPad = 8;      // padding on sS/sP's contiguous (N) dimension
// Padding sQ/sK's row stride (head_dim=128, a multiple of the 128-byte/
// 32-bank smem cycle) was tried to fix an ncu-reported LDSM bank-conflict
// hotspot, but measured slower in practice (ldmatrix's addressing doesn't
// benefit from simple row padding the way scalar LDS/STS does) -- left at 0.
constexpr int kQKPad = 0;

// Tile sizes are kept small enough that two CTAs fit per SM's ~100KB of
// shared memory (Ada): with the previous 32x64 tile only one CTA fit per SM
// (8.3% occupancy, confirmed with ncu). Doubling BLOCK_M/threads while
// halving BLOCK_N keeps the same per-thread fragment sizes but roughly
// halves total shared memory, restoring two CTAs/SM.
using MmaAtom = MMA_Atom<SM80_16x8x16_F32F16F16F32_TN>;
using TiledMma = decltype(make_tiled_mma(MmaAtom{}, Layout<Shape<_2, _2, _1>>{}));

struct SharedStorage {
  Element sQ[kBlockM * (kHeadDim + kQKPad)];
  Element sK[kBlockN * (kHeadDim + kQKPad)];
  Element sVt[kHeadDim * (kBlockN + kVtPad)];
  float sS[kBlockM * (kBlockN + kSPad)];
  Element sP[kBlockM * (kBlockN + kSPad)];
  float row_max[kBlockM];
  float row_sum[kBlockM];
  float old_scale[kBlockM];
};

__global__ __launch_bounds__(kThreads) void gqa_cute_v2_forward(
    const Element* __restrict__ q, const Element* __restrict__ k,
    const Element* __restrict__ v, Element* __restrict__ output,
    int sequence, int query_heads, int kv_heads) {
  const int q0 = blockIdx.x * kBlockM;
  const int query_head = blockIdx.y;
  const int group_size = query_heads / kv_heads;
  const int kv_head = query_head / group_size;
  const int tid = threadIdx.x;

  extern __shared__ char smem_raw[];
  SharedStorage& smem = *reinterpret_cast<SharedStorage*>(smem_raw);

  // Logical views over the full NHD tensors; head_dim is contiguous.
  auto q_layout = make_layout(make_shape(sequence, query_heads, Int<kHeadDim>{}),
                               make_stride(query_heads * Int<kHeadDim>{}, Int<kHeadDim>{}, Int<1>{}));
  auto kv_layout = make_layout(make_shape(sequence, kv_heads, Int<kHeadDim>{}),
                                make_stride(kv_heads * Int<kHeadDim>{}, Int<kHeadDim>{}, Int<1>{}));
  Tensor mQ = make_tensor(make_gmem_ptr(q), q_layout);
  Tensor mK = make_tensor(make_gmem_ptr(k), kv_layout);
  Tensor mV = make_tensor(make_gmem_ptr(v), kv_layout);
  Tensor mO = make_tensor(make_gmem_ptr(output), q_layout);

  Tensor sQ = make_tensor(make_smem_ptr(smem.sQ),
                           make_layout(make_shape(Int<kBlockM>{}, Int<kHeadDim>{}),
                                       make_stride(Int<kHeadDim + kQKPad>{}, Int<1>{})));
  Tensor sK = make_tensor(make_smem_ptr(smem.sK),
                           make_layout(make_shape(Int<kBlockN>{}, Int<kHeadDim>{}),
                                       make_stride(Int<kHeadDim + kQKPad>{}, Int<1>{})));
  // V transposed to (head_dim, BLOCK_N) so P@V^T reuses the same TN mma
  // contract (both operands K-major, K = BLOCK_N here).
  Tensor sVt = make_tensor(make_smem_ptr(smem.sVt),
                            make_layout(make_shape(Int<kHeadDim>{}, Int<kBlockN>{}),
                                        make_stride(Int<kBlockN + kVtPad>{}, Int<1>{})));
  Tensor sS = make_tensor(make_smem_ptr(smem.sS),
                           make_layout(make_shape(Int<kBlockM>{}, Int<kBlockN>{}),
                                       make_stride(Int<kBlockN + kSPad>{}, Int<1>{})));
  Tensor sP = make_tensor(make_smem_ptr(smem.sP),
                           make_layout(make_shape(Int<kBlockM>{}, Int<kBlockN>{}),
                                       make_stride(Int<kBlockN + kSPad>{}, Int<1>{})));

  TiledMma tiled_mma;
  ThrMMA thr_mma = tiled_mma.get_slice(tid);

  // Shared->register fragment loads go through the ldmatrix copy atom
  // instead of the generic per-thread copy: ldmatrix moves a full 8x8
  // (or 4x 8x8) chunk per instruction, which matters a lot here since
  // profiling showed the naive element-wise smem copy saturating L1TEX.
  // Q, K, P and V^t are all stored K-major (reduction dim contiguous), so
  // the same non-transposing "_N" atom works for every operand.
  using S2RCopyAtomA = Copy_Atom<SM75_U32x4_LDSM_N, Element>;
  using S2RCopyAtomB = Copy_Atom<SM75_U32x2_LDSM_N, Element>;
  TiledCopy s2r_copy_a = make_tiled_copy_A(S2RCopyAtomA{}, tiled_mma);
  ThrCopy s2r_thr_a = s2r_copy_a.get_slice(tid);
  TiledCopy s2r_copy_b = make_tiled_copy_B(S2RCopyAtomB{}, tiled_mma);
  ThrCopy s2r_thr_b = s2r_copy_b.get_slice(tid);

  // Coordinate tensors: tCcO(i)/tCcS(i) give the logical (row,col) that
  // register element i of a same-shaped C fragment corresponds to.
  Tensor cO = make_identity_tensor(Shape<Int<kBlockM>, Int<kHeadDim>>{});
  Tensor tCcO = thr_mma.partition_C(cO);
  Tensor cS = make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{});
  Tensor tCcS = thr_mma.partition_C(cS);

  // Load this CTA's Q tile once; it stays resident for the whole KV loop.
  for (int lin = tid; lin < kBlockM * kHeadDim; lin += kThreads) {
    const int row = lin / kHeadDim, d = lin - row * kHeadDim;
    const int qpos = q0 + row;
    sQ(row, d) = (qpos < sequence) ? mQ(qpos, query_head, d) : Element(0.0f);
  }
  __syncthreads();

  // Q's register fragment is loaded once and reused every KV iteration.
  Tensor tCrQ = thr_mma.partition_fragment_A(sQ);
  Tensor tXsQ = s2r_thr_a.partition_S(sQ);
  Tensor tXrQ = s2r_thr_a.retile_D(tCrQ);
  copy(s2r_copy_a, tXsQ, tXrQ);

  Tensor tCrO = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kHeadDim>>{});
  clear(tCrO);
  for (int r = tid; r < kBlockM; r += kThreads) {
    smem.row_max[r] = -INFINITY;
    smem.row_sum[r] = 0.0f;
  }
  __syncthreads();

  const float scale = rsqrtf(float(kHeadDim));
  const int key_limit = min(sequence, q0 + kBlockM);  // causal upper bound
  const int num_kv_tiles = (key_limit + kBlockN - 1) / kBlockN;

  for (int t = 0; t < num_kv_tiles; ++t) {
    const int kv_tile_start = t * kBlockN;
    const int valid_n = min(kBlockN, sequence - kv_tile_start);

    for (int lin = tid; lin < kBlockN * kHeadDim; lin += kThreads) {
      const int n = lin / kHeadDim, d = lin - n * kHeadDim;
      const int kpos = kv_tile_start + n;
      const bool in_range = n < valid_n;
      sK(n, d) = in_range ? mK(kpos, kv_head, d) : Element(0.0f);
      sVt(d, n) = in_range ? mV(kpos, kv_head, d) : Element(0.0f);
    }
    __syncthreads();

    // S = scale * Q @ K^T, entirely on tensor cores. Q's fragment (tCrQ)
    // was already loaded once before the loop.
    Tensor tCrK = thr_mma.partition_fragment_B(sK);
    Tensor tXsK = s2r_thr_b.partition_S(sK);
    Tensor tXrK = s2r_thr_b.retile_D(tCrK);
    copy(s2r_copy_b, tXsK, tXrK);
    Tensor tCrS = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});
    clear(tCrS);
    gemm(tiled_mma, tCrQ, tCrK, tCrS);

    // Scatter the score fragment into a plain [row][col] shared tile,
    // applying the causal mask and out-of-range padding as -inf.
    Tensor tCsS = thr_mma.partition_C(sS);
    CUTE_UNROLL
    for (int i = 0; i < size(tCrS); ++i) {
      const int row = get<0>(tCcS(i));
      const int col = get<1>(tCcS(i));
      const int qpos = q0 + row, kpos = kv_tile_start + col;
      const bool valid = col < valid_n && kpos <= qpos && qpos < sequence;
      tCsS(i) = valid ? tCrS(i) * scale : -INFINITY;
    }
    __syncthreads();

    // Online softmax: 4 consecutive threads cooperatively reduce one row
    // (kThreads / 4 == kBlockM, so every row gets exactly one quad).
    {
      const int lane = tid & 3;
      const int row = tid >> 2;
      float local_max = -INFINITY;
      for (int c = lane; c < kBlockN; c += 4)
        local_max = fmaxf(local_max, sS(row, c));
      for (int off = 1; off < 4; off <<= 1)
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off, 4));

      const float old_max = smem.row_max[row];
      const float new_max = fmaxf(old_max, local_max);
      const float old_scale = __expf(old_max - new_max);

      float local_sum = 0.0f;
      for (int c = lane; c < kBlockN; c += 4) {
        const float s = sS(row, c);
        const float p = (s == -INFINITY) ? 0.0f : __expf(s - new_max);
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
    Tensor tCrDelta = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kHeadDim>>{});
    clear(tCrDelta);
    gemm(tiled_mma, tCrP, tCrVt, tCrDelta);

    CUTE_UNROLL
    for (int i = 0; i < size(tCrO); ++i) {
      const int row = get<0>(tCcO(i));
      tCrO(i) = tCrO(i) * smem.old_scale[row] + tCrDelta(i);
    }
    __syncthreads();  // sK/sVt/sS/sP are about to be overwritten
  }

  Tensor tCrO_half = make_fragment_like<Element>(tCrO);
  CUTE_UNROLL
  for (int i = 0; i < size(tCrO); ++i) {
    const int row = get<0>(tCcO(i));
    const float denom = smem.row_sum[row];
    tCrO_half(i) = Element(denom > 0.0f ? tCrO(i) / denom : 0.0f);
  }

  Element* gO_ptr = output + (size_t(q0) * query_heads + query_head) * kHeadDim;
  auto gO_layout = make_layout(make_shape(Int<kBlockM>{}, Int<kHeadDim>{}),
                                make_stride(query_heads * kHeadDim, Int<1>{}));
  Tensor gO_tile = make_tensor(make_gmem_ptr(gO_ptr), gO_layout);
  Tensor tCgO = thr_mma.partition_C(gO_tile);
  CUTE_UNROLL
  for (int i = 0; i < size(tCrO); ++i) {
    const int row = get<0>(tCcO(i));
    if (q0 + row < sequence) tCgO(i) = tCrO_half(i);
  }
}

static cudaError_t launch_gqa_cute_v2(const half* q, const half* k, const half* v,
                                      half* output, int sequence, int query_heads,
                                      int kv_heads, cudaStream_t stream = nullptr) {
  static bool attribute_set = false;
  const size_t smem_bytes = sizeof(SharedStorage);
  if (!attribute_set) {
    cudaError_t err = cudaFuncSetAttribute(
        gqa_cute_v2_forward, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem_bytes));
    if (err != cudaSuccess) return err;
    attribute_set = true;
  }
  const dim3 grid((sequence + kBlockM - 1) / kBlockM, query_heads);
  gqa_cute_v2_forward<<<grid, kThreads, smem_bytes, stream>>>(
      reinterpret_cast<const Element*>(q), reinterpret_cast<const Element*>(k),
      reinterpret_cast<const Element*>(v), reinterpret_cast<Element*>(output), sequence,
      query_heads, kv_heads);
  return cudaGetLastError();
}

static int parse_positive(const char* text, const char* name) {
  char* end = nullptr;
  const long value = std::strtol(text, &end, 10);
  if (*text == '\0' || *end != '\0' || value <= 0 || value > 1000000) {
    std::fprintf(stderr, "Invalid %s: %s\n", name, text);
    std::exit(EXIT_FAILURE);
  }
  return int(value);
}

// Validate selected output rows in FP32 without constructing an S x S matrix.
static double validate_samples(const std::vector<half>& q, const std::vector<half>& k,
                               const std::vector<half>& v, const std::vector<half>& output,
                               int sequence, int query_heads, int kv_heads) {
  const int group_size = query_heads / kv_heads;
  const float scale = 1.0f / std::sqrt(float(kHeadDim));
  double max_abs_error = 0.0;

  constexpr int kRowSamples = 8;
  constexpr int kHeadSamples = 4;
  for (int row_sample = 0; row_sample < kRowSamples; ++row_sample) {
    const int query_pos = row_sample * (sequence - 1) / std::max(kRowSamples - 1, 1);
    for (int head_sample = 0; head_sample < kHeadSamples; ++head_sample) {
      const int query_head = head_sample * (query_heads - 1) / std::max(kHeadSamples - 1, 1);
      const int kv_head = query_head / group_size;
      const size_t q_base = (size_t(query_pos) * query_heads + query_head) * kHeadDim;

      std::vector<float> scores(query_pos + 1);
      float maximum = -INFINITY;
      for (int key_pos = 0; key_pos <= query_pos; ++key_pos) {
        const size_t kv_base = (size_t(key_pos) * kv_heads + kv_head) * kHeadDim;
        float dot = 0.0f;
        for (uint32_t d = 0; d < kHeadDim; ++d)
          dot += __half2float(q[q_base + d]) * __half2float(k[kv_base + d]);
        scores[key_pos] = dot * scale;
        maximum = std::max(maximum, scores[key_pos]);
      }
      float denominator = 0.0f;
      for (float& score : scores) {
        score = std::exp(score - maximum);
        denominator += score;
      }
      for (uint32_t d = 0; d < kHeadDim; ++d) {
        float expected = 0.0f;
        for (int key_pos = 0; key_pos <= query_pos; ++key_pos) {
          const size_t v_index = (size_t(key_pos) * kv_heads + kv_head) * kHeadDim + d;
          expected += scores[key_pos] * __half2float(v[v_index]);
        }
        expected /= denominator;
        max_abs_error = std::max(
            max_abs_error, std::abs(double(expected) - __half2float(output[q_base + d])));
      }
    }
  }
  return max_abs_error;
}

int main(int argc, char** argv) {
  int sequence = 1024, query_heads = 32, kv_heads = 8;
  if (argc != 1 && argc != 4) {
    std::fprintf(stderr, "Usage: %s [sequence query_heads kv_heads]\n", argv[0]);
    return EXIT_FAILURE;
  }
  if (argc == 4) {
    sequence = parse_positive(argv[1], "sequence");
    query_heads = parse_positive(argv[2], "query_heads");
    kv_heads = parse_positive(argv[3], "kv_heads");
  }
  if (query_heads % kv_heads != 0) {
    std::fprintf(stderr, "query_heads must be divisible by kv_heads\n");
    return EXIT_FAILURE;
  }

  const size_t q_elements = size_t(sequence) * query_heads * kHeadDim;
  const size_t kv_elements = size_t(sequence) * kv_heads * kHeadDim;
  std::vector<half> h_q(q_elements), h_k(kv_elements), h_v(kv_elements);
  std::vector<half> h_output(q_elements);
  std::mt19937 generator(1234);
  std::uniform_real_distribution<float> distribution(-0.5f, 0.5f);
  for (half& x : h_q) x = __float2half(distribution(generator));
  for (half& x : h_k) x = __float2half(distribution(generator));
  for (half& x : h_v) x = __float2half(distribution(generator));

  half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_output = nullptr;
  CUDA_CHECK(cudaMalloc(&d_q, q_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_k, kv_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_v, kv_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_output, q_elements * sizeof(half)));
  CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_elements * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), kv_elements * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), kv_elements * sizeof(half), cudaMemcpyHostToDevice));

  CUDA_CHECK(launch_gqa_cute_v2(d_q, d_k, d_v, d_output, sequence, query_heads, kv_heads));
  CUDA_CHECK(cudaDeviceSynchronize());

  constexpr int kWarmup = 10;
  constexpr int kIterations = 100;
  for (int i = 0; i < kWarmup; ++i)
    CUDA_CHECK(launch_gqa_cute_v2(d_q, d_k, d_v, d_output, sequence, query_heads, kv_heads));
  CUDA_CHECK(cudaDeviceSynchronize());

  GpuTimer timer;
  timer.start();
  for (int i = 0; i < kIterations; ++i)
    CUDA_CHECK(launch_gqa_cute_v2(d_q, d_k, d_v, d_output, sequence, query_heads, kv_heads));
  timer.stop();
  timer.sync();

  CUDA_CHECK(cudaMemcpy(h_output.data(), d_output, q_elements * sizeof(half),
                        cudaMemcpyDeviceToHost));
  const double max_abs =
      validate_samples(h_q, h_k, h_v, h_output, sequence, query_heads, kv_heads);
  const bool passed = max_abs < 2e-2;
  const double mha_kv_mib =
      2.0 * sequence * query_heads * kHeadDim * sizeof(half) / (1024.0 * 1024.0);
  const double gqa_kv_mib =
      2.0 * sequence * kv_heads * kHeadDim * sizeof(half) / (1024.0 * 1024.0);

  std::printf("=== CuTe v2 (tensor-core) grouped-query attention ===\n");
  std::printf("S=%d Hq=%d Hkv=%d D=%d causal=yes FP16 (group size=%d)\n", sequence,
              query_heads, kv_heads, kHeadDim, query_heads / kv_heads);
  std::printf("Average kernel time: %.3f ms (%d iterations)\n",
              timer.elapsed_millis() / kIterations, kIterations);
  std::printf("K/V storage: %.2f MiB vs %.2f MiB for MHA (%.1fx smaller)\n", gqa_kv_mib,
              mha_kv_mib, mha_kv_mib / gqa_kv_mib);
  std::printf("Sampled validation: %s (max abs %.3e)\n", passed ? "PASS" : "FAIL", max_abs);

  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_k));
  CUDA_CHECK(cudaFree(d_v));
  CUDA_CHECK(cudaFree(d_output));
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
