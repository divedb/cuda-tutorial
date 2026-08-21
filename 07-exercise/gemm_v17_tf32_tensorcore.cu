// v17: TF32 tensor-core GEMM, benchmarked against both cuBLAS math modes.
//
// v16 established that the FP32 gap to cuBLAS is not a math-unit problem: both
// kernels are FMA-pipeline bound at ~57.5%, and cuBLAS's own SGEMM
// (ampere_sgemm_128x64_nn) never touches a tensor core. This version answers
// the follow-up question -- what do the tensor cores actually buy -- by keeping
// v16's memory pipeline and replacing only the inner loop.
//
// The arithmetic changes, so this is not a drop-in replacement for v16:
// TF32 keeps FP32's 8-bit exponent but truncates the mantissa to 10 bits, so
// every input is rounded before it enters the multiplier. Products still
// accumulate in full FP32. The fair reference is therefore cuBLAS with
// CUBLAS_TF32_TENSOR_OP_MATH, which makes exactly the same trade; the FP32
// reference is kept in the table to show the accuracy cost of that choice.
//
// Structure carried over from v16:
//   - 128x128 block tile fed by 16-byte global loads,
//   - double-buffered shared memory with the next tile's loads issued before
//     the current tile's math,
//   - trailing tiles slid back in bounds so the inner loop never predicates.
// What is new is the warp tile: instead of an outer product of register
// fragments driving FFMAs, each warp issues wmma 16x16x8 TF32 operations,
// which the compiler lowers to mma.sync.
//
// Usage: ./gemm_v17_tf32_tensorcore [M] [N] [K] [repetitions]

#include <cublas_v2.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "helpers.h"

using namespace nvcuda;

#define CUBLAS_CHECK(call)                                             \
  do {                                                                 \
    cublasStatus_t status_ = (call);                                   \
    if (status_ != CUBLAS_STATUS_SUCCESS) {                            \
      fprintf(stderr, "cuBLAS error at %s:%d - status %d\n", __FILE__, \
              __LINE__, static_cast<int>(status_));                    \
      exit(EXIT_FAILURE);                                              \
    }                                                                  \
  } while (0)

constexpr int WARP_SIZE = 32;

// The only TF32 shape the wmma API exposes.
constexpr int MMA_M = 16;
constexpr int MMA_N = 16;
constexpr int MMA_K = 8;

static int g_sm_count = 80;

__device__ __forceinline__ float4& as_float4(float* address) {
  return *reinterpret_cast<float4*>(address);
}

__device__ __forceinline__ const float4& as_float4(const float* address) {
  return *reinterpret_cast<const float4*>(address);
}

// Round to TF32 on the way into shared memory rather than after every fragment
// load. Each element is read out of shared memory once per warp that needs it
// and once per fragment column, so converting at the store point does the work
// a few times instead of tens of times, and keeps the rounding off the inner
// loop entirely. The result is identical: the values the fragments see have
// already been rounded to nearest, so the tensor core's own truncation of the
// low mantissa bits is a no-op.
__device__ __forceinline__ float4 round_to_tf32(float4 value) {
  value.x = wmma::__float_to_tf32(value.x);
  value.y = wmma::__float_to_tf32(value.y);
  value.z = wmma::__float_to_tf32(value.z);
  value.w = wmma::__float_to_tf32(value.w);
  return value;
}

// C = alpha * A * B + beta * C, row-major, TF32 multiplies with FP32
// accumulation. K is the row stride of A; k_len is the tile-aligned prefix of
// it this launch consumes.
template <int BM, int BN, int BK, int WM, int WN, int NUM_THREADS,
          int GROUP_M = 1, int MIN_BLOCKS = 2>
__global__ void __launch_bounds__(NUM_THREADS, MIN_BLOCKS)
    gemm_tf32(const float* __restrict__ A, const float* __restrict__ B,
              float* __restrict__ C, int M, int N, int K, float alpha,
              float beta, int k_len) {
  constexpr int WARPS_M = BM / WM;
  constexpr int WARPS_N = BN / WN;
  static_assert(WARPS_M * WARPS_N * WARP_SIZE == NUM_THREADS,
                "block tile must be covered by exactly NUM_THREADS threads");
  constexpr int FRAG_M = WM / MMA_M;
  constexpr int FRAG_N = WN / MMA_N;
  static_assert(FRAG_M * MMA_M == WM && FRAG_N * MMA_N == WN, "ragged warp");
  static_assert(BK % MMA_K == 0, "K tile must be a whole number of mma steps");

  // Padding the shared rows breaks the bank aliasing that the fragment loads
  // would otherwise hit: a warp reads one column group of A per step, and an
  // unpadded stride of BK (a multiple of 32 banks) would land every group in
  // the same banks. Four floats keeps every row start 16-byte aligned so the
  // tile stores stay vectorized.
  constexpr int A_STRIDE = BK + 4;
  constexpr int B_STRIDE = BN + 4;

  constexpr int A_ROW_STRIDE = (NUM_THREADS * 4) / BK;
  constexpr int B_ROW_STRIDE = NUM_THREADS / (BN / 4);
  constexpr int A_PASSES = BM / A_ROW_STRIDE;
  constexpr int B_PASSES = BK / B_ROW_STRIDE;
  static_assert(A_PASSES * A_ROW_STRIDE == BM && B_PASSES * B_ROW_STRIDE == BK,
                "tile must be an integral number of load passes");

  __shared__ float a_tile[2][BM * A_STRIDE];
  __shared__ float b_tile[2][BK * B_STRIDE];

  const int thread_id = threadIdx.x;
  const int warp_id = thread_id / WARP_SIZE;
  const int warp_m = warp_id / WARPS_N;
  const int warp_n = warp_id % WARPS_N;

  int tile_m = blockIdx.y;
  int tile_n = blockIdx.x;
  if (GROUP_M > 1) {
    const int linear = blockIdx.y * gridDim.x + blockIdx.x;
    const int group_blocks = GROUP_M * gridDim.x;
    const int group = linear / group_blocks;
    const int first_m = group * GROUP_M;
    const int group_rows = min(static_cast<int>(gridDim.y) - first_m, GROUP_M);
    const int within = linear - group * group_blocks;
    tile_m = first_m + within % group_rows;
    tile_n = within / group_rows;
  }

  // Trailing tiles are slid back to end at the matrix edge, as in v16.
  const int own_m = tile_m * BM;
  const int own_n = tile_n * BN;
  const int origin_m = min(own_m, M - BM);
  const int origin_n = min(own_n, N - BN);
  const bool clamped = (origin_m != own_m) || (origin_n != own_n);

  A += static_cast<size_t>(origin_m) * K;
  B += origin_n;
  C += static_cast<size_t>(origin_m) * N + origin_n;

  const int a_load_row = thread_id / (BK / 4);
  const int a_load_col = (thread_id % (BK / 4)) * 4;
  const int b_load_row = thread_id / (BN / 4);
  const int b_load_col = (thread_id % (BN / 4)) * 4;

  wmma::fragment<wmma::accumulator, MMA_M, MMA_N, MMA_K, float> acc[FRAG_M]
                                                                   [FRAG_N];
#pragma unroll
  for (int i = 0; i < FRAG_M; ++i) {
#pragma unroll
    for (int j = 0; j < FRAG_N; ++j) {
      wmma::fill_fragment(acc[i][j], 0.0f);
    }
  }

  float4 a_stage[A_PASSES];
  float4 b_stage[B_PASSES];

#pragma unroll
  for (int p = 0; p < A_PASSES; ++p) {
    a_stage[p] =
        as_float4(&A[(a_load_row + p * A_ROW_STRIDE) * K + a_load_col]);
  }
#pragma unroll
  for (int p = 0; p < B_PASSES; ++p) {
    b_stage[p] =
        as_float4(&B[(b_load_row + p * B_ROW_STRIDE) * N + b_load_col]);
  }
#pragma unroll
  for (int p = 0; p < A_PASSES; ++p) {
    as_float4(
        &a_tile[0][(a_load_row + p * A_ROW_STRIDE) * A_STRIDE + a_load_col]) =
        round_to_tf32(a_stage[p]);
  }
#pragma unroll
  for (int p = 0; p < B_PASSES; ++p) {
    as_float4(
        &b_tile[0][(b_load_row + p * B_ROW_STRIDE) * B_STRIDE + b_load_col]) =
        round_to_tf32(b_stage[p]);
  }
  __syncthreads();

  int buffer = 0;
  for (int tile_k = 0; tile_k < k_len; tile_k += BK) {
    const bool has_next = tile_k + BK < k_len;
    if (has_next) {
      const float* next_a = A + BK;
      const float* next_b = B + static_cast<size_t>(BK) * N;
#pragma unroll
      for (int p = 0; p < A_PASSES; ++p) {
        a_stage[p] = as_float4(
            &next_a[(a_load_row + p * A_ROW_STRIDE) * K + a_load_col]);
      }
#pragma unroll
      for (int p = 0; p < B_PASSES; ++p) {
        b_stage[p] = as_float4(
            &next_b[(b_load_row + p * B_ROW_STRIDE) * N + b_load_col]);
      }
    }

#pragma unroll
    for (int step = 0; step < BK / MMA_K; ++step) {
      wmma::fragment<wmma::matrix_a, MMA_M, MMA_N, MMA_K, wmma::precision::tf32,
                     wmma::row_major>
          a_frag[FRAG_M];
      wmma::fragment<wmma::matrix_b, MMA_M, MMA_N, MMA_K, wmma::precision::tf32,
                     wmma::row_major>
          b_frag[FRAG_N];

#pragma unroll
      for (int i = 0; i < FRAG_M; ++i) {
        wmma::load_matrix_sync(
            a_frag[i],
            &a_tile[buffer]
                   [(warp_m * WM + i * MMA_M) * A_STRIDE + step * MMA_K],
            A_STRIDE);
      }
#pragma unroll
      for (int j = 0; j < FRAG_N; ++j) {
        wmma::load_matrix_sync(b_frag[j],
                               &b_tile[buffer][(step * MMA_K) * B_STRIDE +
                                               warp_n * WN + j * MMA_N],
                               B_STRIDE);
      }

#pragma unroll
      for (int i = 0; i < FRAG_M; ++i) {
#pragma unroll
        for (int j = 0; j < FRAG_N; ++j) {
          wmma::mma_sync(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
        }
      }
    }

    if (has_next) {
      A += BK;
      B += static_cast<size_t>(BK) * N;
      const int next_buffer = buffer ^ 1;
#pragma unroll
      for (int p = 0; p < A_PASSES; ++p) {
        as_float4(
            &a_tile[next_buffer][(a_load_row + p * A_ROW_STRIDE) * A_STRIDE +
                                 a_load_col]) = round_to_tf32(a_stage[p]);
      }
#pragma unroll
      for (int p = 0; p < B_PASSES; ++p) {
        as_float4(
            &b_tile[next_buffer][(b_load_row + p * B_ROW_STRIDE) * B_STRIDE +
                                 b_load_col]) = round_to_tf32(b_stage[p]);
      }
      __syncthreads();
      buffer = next_buffer;
    }
  }

  // Epilogue. The accumulator layout is opaque through the wmma API, so a
  // clamped tile cannot predicate stores element by element. It stages one
  // fragment at a time through the (now dead) shared A tile instead and copies
  // out the part it owns.
  if (!clamped) {
#pragma unroll
    for (int i = 0; i < FRAG_M; ++i) {
#pragma unroll
      for (int j = 0; j < FRAG_N; ++j) {
        float* tile_c =
            C + (warp_m * WM + i * MMA_M) * N + warp_n * WN + j * MMA_N;
        if (alpha != 1.0f || beta != 0.0f) {
          wmma::fragment<wmma::accumulator, MMA_M, MMA_N, MMA_K, float>
              previous;
          wmma::load_matrix_sync(previous, tile_c, N, wmma::mem_row_major);
#pragma unroll
          for (int t = 0; t < acc[i][j].num_elements; ++t) {
            acc[i][j].x[t] = alpha * acc[i][j].x[t] + beta * previous.x[t];
          }
        }
        wmma::store_matrix_sync(tile_c, acc[i][j], N, wmma::mem_row_major);
      }
    }
    return;
  }

  __syncthreads();
  float* stage = &a_tile[0][warp_id * (MMA_M * MMA_N)];
  const int lane_id = thread_id % WARP_SIZE;
#pragma unroll
  for (int i = 0; i < FRAG_M; ++i) {
#pragma unroll
    for (int j = 0; j < FRAG_N; ++j) {
      wmma::store_matrix_sync(stage, acc[i][j], MMA_N, wmma::mem_row_major);
      __syncwarp();
      const int base_row = warp_m * WM + i * MMA_M;
      const int base_col = warp_n * WN + j * MMA_N;
      for (int index = lane_id; index < MMA_M * MMA_N; index += WARP_SIZE) {
        const int row = base_row + index / MMA_N;
        const int col = base_col + index % MMA_N;
        if (origin_m + row < own_m || origin_n + col < own_n) {
          continue;  // owned by the neighbouring tile
        }
        float* target = &C[static_cast<size_t>(row) * N + col];
        *target = beta != 0.0f ? alpha * stage[index] + beta * *target
                               : alpha * stage[index];
      }
      __syncwarp();
    }
  }
}

// Bounds-checked FP32 kernel over an arbitrary sub-rectangle of C and range of
// K. Used for the K remainder and for shapes the tensor-core kernel cannot
// address. Kept in FP32 deliberately: it runs on a sliver of the work, and
// matching v17's precision there is not worth a second tensor-core path.
template <int BM, int BN, int BK, int TM, int TN, int NUM_THREADS>
__global__ void gemm_generic(const float* __restrict__ A,
                             const float* __restrict__ B, float* __restrict__ C,
                             int M, int N, int K, float alpha, float beta,
                             int row0, int col0, int rows, int cols, int k0,
                             int k_len) {
  static_assert(BM * BN == NUM_THREADS * TM * TN, "ragged thread mapping");
  __shared__ float a_tile[BM][BK];
  __shared__ float b_tile[BK][BN];

  A += static_cast<size_t>(row0) * K + k0;
  B += static_cast<size_t>(k0) * N + col0;
  C += static_cast<size_t>(row0) * N + col0;

  const int thread_id = threadIdx.x;
  const int block_row = blockIdx.y * BM;
  const int block_col = blockIdx.x * BN;
  const int thread_row = (thread_id / (BN / TN)) * TM;
  const int thread_col = (thread_id % (BN / TN)) * TN;

  float accum[TM][TN] = {};

  for (int tile_k = 0; tile_k < k_len; tile_k += BK) {
    for (int index = thread_id; index < BM * BK; index += NUM_THREADS) {
      const int row = index / BK, col = index % BK;
      a_tile[row][col] =
          (block_row + row < rows && tile_k + col < k_len)
              ? A[static_cast<size_t>(block_row + row) * K + tile_k + col]
              : 0.0f;
    }
    for (int index = thread_id; index < BK * BN; index += NUM_THREADS) {
      const int row = index / BN, col = index % BN;
      b_tile[row][col] =
          (tile_k + row < k_len && block_col + col < cols)
              ? B[static_cast<size_t>(tile_k + row) * N + block_col + col]
              : 0.0f;
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < BK; ++k) {
#pragma unroll
      for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          accum[i][j] += a_tile[thread_row + i][k] * b_tile[k][thread_col + j];
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < TM; ++i) {
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int row = block_row + thread_row + i;
      const int col = block_col + thread_col + j;
      if (row < rows && col < cols) {
        float* target = &C[static_cast<size_t>(row) * N + col];
        *target = beta != 0.0f ? alpha * accum[i][j] + beta * *target
                               : alpha * accum[i][j];
      }
    }
  }
}

static void launch_generic_region(const float* A, const float* B, float* C,
                                  int M, int N, int K, float alpha, float beta,
                                  int row0, int col0, int rows, int cols,
                                  int k0, int k_len) {
  if (rows <= 0 || cols <= 0 || k_len <= 0) {
    return;
  }
  const long coarse_blocks =
      static_cast<long>((cols + 63) / 64) * ((rows + 63) / 64);
  if (coarse_blocks >= g_sm_count) {
    const dim3 grid((cols + 63) / 64, (rows + 63) / 64);
    gemm_generic<64, 64, 16, 4, 4, 256><<<grid, 256>>>(
        A, B, C, M, N, K, alpha, beta, row0, col0, rows, cols, k0, k_len);
  } else {
    const dim3 grid((cols + 31) / 32, (rows + 31) / 32);
    gemm_generic<32, 32, 16, 4, 4, 64><<<grid, 64>>>(
        A, B, C, M, N, K, alpha, beta, row0, col0, rows, cols, k0, k_len);
  }
}

// ---------------------------------------------------------------------------
// Launch configurations
// ---------------------------------------------------------------------------

struct Config {
  const char* name;
  void (*launch)(const float*, const float*, float*, int, int, int, float,
                 float);
  bool (*fits)(int, int, int);
};

template <int BM, int BN, int BK, int WM, int WN, int NUM_THREADS,
          int GROUP_M = 1, int MIN_BLOCKS = 2>
void launch_tf32(const float* A, const float* B, float* C, int M, int N, int K,
                 float alpha, float beta) {
  const int aligned_k = (K / BK) * BK;
  const dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  gemm_tf32<BM, BN, BK, WM, WN, NUM_THREADS, GROUP_M, MIN_BLOCKS>
      <<<grid, NUM_THREADS>>>(A, B, C, M, N, K, alpha, beta, aligned_k);
  launch_generic_region(A, B, C, M, N, K, alpha, 1.0f, 0, 0, M, N, aligned_k,
                        K - aligned_k);
}

template <int BM, int BN, int BK>
bool fits_tf32(int M, int N, int K) {
  return M >= BM && N >= BN && K >= BK && N % 4 == 0 && K % 4 == 0;
}

void launch_generic(const float* A, const float* B, float* C, int M, int N,
                    int K, float alpha, float beta) {
  launch_generic_region(A, B, C, M, N, K, alpha, beta, 0, 0, M, N, 0, K);
}

bool fits_any(int, int, int) { return true; }

// Entry point. The trade-off differs from v16's: wmma fragments are expensive
// in registers (198 per thread for the 64x32 warp tile), so occupancy is the
// binding constraint, and the small tile that keeps four warps in flight wins
// everywhere except the largest problems, where arithmetic intensity finally
// dominates.
void sgemm_v17(const float* A, const float* B, float* C, int M, int N, int K,
               float alpha, float beta) {
  if (N % 4 == 0 && K % 4 == 0 && K >= 16) {
    const long tiles_128x128 =
        static_cast<long>((M + 127) / 128) * ((N + 127) / 128);
    if (M >= 128 && N >= 128 && tiles_128x128 >= 12L * g_sm_count) {
      launch_tf32<128, 128, 16, 64, 64, 128>(A, B, C, M, N, K, alpha, beta);
      return;
    }
    if (M >= 64 && N >= 64) {
      launch_tf32<64, 64, 16, 32, 32, 128>(A, B, C, M, N, K, alpha, beta);
      return;
    }
  }
  launch_generic_region(A, B, C, M, N, K, alpha, beta, 0, 0, M, N, 0, K);
}

static const Config kConfigs[] = {
    {"v17 auto-dispatch (any shape)", sgemm_v17, fits_any},
    {"128x128x16 w64x32 (256t)", launch_tf32<128, 128, 16, 64, 32, 256>,
     fits_tf32<128, 128, 16>},
    {"128x128x16 w64x32 (256t) swz8", launch_tf32<128, 128, 16, 64, 32, 256, 8>,
     fits_tf32<128, 128, 16>},
    {"128x128x16 w32x64 (256t)", launch_tf32<128, 128, 16, 32, 64, 256>,
     fits_tf32<128, 128, 16>},
    {"128x128x16 w64x64 (128t)", launch_tf32<128, 128, 16, 64, 64, 128>,
     fits_tf32<128, 128, 16>},
    {"128x64x16  w64x32 (128t)", launch_tf32<128, 64, 16, 64, 32, 128>,
     fits_tf32<128, 64, 16>},
    {"128x64x16  w64x32 (128t) swz8", launch_tf32<128, 64, 16, 64, 32, 128, 8>,
     fits_tf32<128, 64, 16>},
    {"64x128x16  w32x64 (128t)", launch_tf32<64, 128, 16, 32, 64, 128>,
     fits_tf32<64, 128, 16>},
    {"64x64x16   w32x32 (128t)", launch_tf32<64, 64, 16, 32, 32, 128>,
     fits_tf32<64, 64, 16>},
    {"64x64x32   w32x32 (128t)", launch_tf32<64, 64, 32, 32, 32, 128>,
     fits_tf32<64, 64, 32>},
    {"128x64x16  w32x32 (256t)", launch_tf32<128, 64, 16, 32, 32, 256>,
     fits_tf32<128, 64, 16>},
    {"64x128x16  w32x32 (256t)", launch_tf32<64, 128, 16, 32, 32, 256>,
     fits_tf32<64, 128, 16>},
    {"128x128x16 w32x32 (512t)", launch_tf32<128, 128, 16, 32, 32, 512>,
     fits_tf32<128, 128, 16>},
    {"128x64x16  w64x64 (64t)", launch_tf32<128, 64, 16, 64, 64, 64>,
     fits_tf32<128, 64, 16>},
    {"generic FP32 (bounds-checked)", launch_generic, fits_any},
};
constexpr int kConfigCount = sizeof(kConfigs) / sizeof(kConfigs[0]);

// ---------------------------------------------------------------------------
// Benchmark harness
// ---------------------------------------------------------------------------

static float time_kernel(void (*launch)(const float*, const float*, float*, int,
                                        int, int, float, float),
                         const float* dA, const float* dB, float* dC, int M,
                         int N, int K, int repetitions) {
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  for (int i = 0; i < 5; ++i) {
    launch(dA, dB, dC, M, N, K, 1.0f, 0.0f);
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK_LAST();

  float best = 0.0f;
  for (int round = 0; round < 3; ++round) {
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < repetitions; ++i) {
      launch(dA, dB, dC, M, N, K, 1.0f, 0.0f);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float milliseconds = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    milliseconds /= repetitions;
    if (round == 0 || milliseconds < best) {
      best = milliseconds;
    }
  }
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  return best;
}

static cublasHandle_t g_handle = nullptr;

static void launch_cublas(const float* A, const float* B, float* C, int M,
                          int N, int K, float alpha, float beta) {
  // cuBLAS is column-major; feeding it the row-major buffers as transposes
  // computes C^T = B^T * A^T, which is the same C in row-major order.
  CUBLAS_CHECK(cublasSgemm(g_handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                           B, N, A, K, &beta, C, N));
}

static void launch_cublas_fp32(const float* A, const float* B, float* C, int M,
                               int N, int K, float alpha, float beta) {
  CUBLAS_CHECK(cublasSetMathMode(g_handle, CUBLAS_DEFAULT_MATH));
  launch_cublas(A, B, C, M, N, K, alpha, beta);
}

static void launch_cublas_tf32(const float* A, const float* B, float* C, int M,
                               int N, int K, float alpha, float beta) {
  CUBLAS_CHECK(cublasSetMathMode(g_handle, CUBLAS_TF32_TENSOR_OP_MATH));
  launch_cublas(A, B, C, M, N, K, alpha, beta);
}

static double tflops(int M, int N, int K, float milliseconds) {
  return 2.0 * M * N * K / (milliseconds * 1e-3) / 1e12;
}

// Maximum relative deviation from the FP32 cuBLAS result. For the TF32 paths
// this is dominated by the 10-bit input mantissa, not by anything the kernel
// does, so it is reported rather than used as a pass/fail bound; the bound
// itself is loose enough to catch a genuinely wrong result.
static double max_relative_error(const std::vector<float>& actual,
                                 const std::vector<float>& expected) {
  double worst = 0.0;
  for (size_t i = 0; i < actual.size(); ++i) {
    const double scale =
        std::max(1.0, std::fabs(static_cast<double>(expected[i])));
    worst = std::max(worst, std::fabs(actual[i] - expected[i]) / scale);
  }
  return worst;
}

int main(int argc, char** argv) {
  const int M = argc > 1 ? std::atoi(argv[1]) : 1024;
  const int N = argc > 2 ? std::atoi(argv[2]) : 1024;
  const int K = argc > 3 ? std::atoi(argv[3]) : 1024;
  const int repetitions = argc > 4 ? std::atoi(argv[4]) : 50;
  if (M <= 0 || N <= 0 || K <= 0 || repetitions <= 0) {
    fprintf(stderr, "Usage: %s [M] [N] [K] [repetitions]\n", argv[0]);
    return EXIT_FAILURE;
  }

  cudaDeviceProp props;
  CUDA_CHECK(cudaGetDeviceProperties(&props, 0));
  g_sm_count = props.multiProcessorCount;
  printf("Device: %s (sm_%d%d, %d SMs)\n", props.name, props.major, props.minor,
         props.multiProcessorCount);
  printf("Problem: C[%d x %d] = A[%d x %d] * B[%d x %d], %d repetitions\n", M,
         N, M, K, K, N, repetitions);
  printf(
      "Error column is relative to FP32 cuBLAS; TF32 rounds inputs to a\n"
      "10-bit mantissa, so ~1e-3 there is expected, not a defect.\n\n");

  std::vector<float> hA(static_cast<size_t>(M) * K);
  std::vector<float> hB(static_cast<size_t>(K) * N);
  for (float& value : hA) value = static_cast<float>(rand()) / RAND_MAX - 0.5f;
  for (float& value : hB) value = static_cast<float>(rand()) / RAND_MAX - 0.5f;

  float *dA = nullptr, *dB = nullptr, *dC = nullptr;
  CUDA_CHECK(cudaMalloc(&dA, hA.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dB, hB.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dC, static_cast<size_t>(M) * N * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(float),
                        cudaMemcpyHostToDevice));

  CUBLAS_CHECK(cublasCreate(&g_handle));

  std::vector<float> reference(static_cast<size_t>(M) * N);
  launch_cublas_fp32(dA, dB, dC, M, N, K, 1.0f, 0.0f);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(reference.data(), dC, reference.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));

  printf("%-32s %10s %12s %10s %11s\n", "kernel", "time (us)", "TFLOP/s",
         "vs TF32", "max rel err");

  const float fp32_ms =
      time_kernel(launch_cublas_fp32, dA, dB, dC, M, N, K, repetitions);
  const float tf32_ms =
      time_kernel(launch_cublas_tf32, dA, dB, dC, M, N, K, repetitions);

  std::vector<float> result(static_cast<size_t>(M) * N);
  CUDA_CHECK(cudaMemset(dC, 0, result.size() * sizeof(float)));
  launch_cublas_tf32(dA, dB, dC, M, N, K, 1.0f, 0.0f);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(result.data(), dC, result.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));

  printf("%-32s %10.2f %12.2f %9.2fx %11s\n", "cuBLAS SGEMM (FP32)",
         fp32_ms * 1e3, tflops(M, N, K, fp32_ms), tf32_ms / fp32_ms,
         "reference");
  printf("%-32s %10.2f %12.2f %9s %11.2e\n", "cuBLAS SGEMM (TF32 tensor op)",
         tf32_ms * 1e3, tflops(M, N, K, tf32_ms), "1.00x",
         max_relative_error(result, reference));

  // Anything this far off is a broken kernel rather than TF32 rounding.
  const double bound = 0.05;
  float best_ms = 0.0f;
  const char* best_name = nullptr;

  for (int i = 0; i < kConfigCount; ++i) {
    const Config& config = kConfigs[i];
    if (!config.fits(M, N, K)) {
      printf("%-32s %10s %12s %10s %11s\n", config.name, "-", "-", "shape n/a",
             "-");
      continue;
    }

    CUDA_CHECK(cudaMemset(dC, 0, result.size() * sizeof(float)));
    config.launch(dA, dB, dC, M, N, K, 1.0f, 0.0f);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaMemcpy(result.data(), dC, result.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    const double error = max_relative_error(result, reference);
    if (error > bound) {
      printf("%-32s %10s %12s %10s %11.2e\n", config.name, "-", "-", "FAILED",
             error);
      continue;
    }

    const float ms =
        time_kernel(config.launch, dA, dB, dC, M, N, K, repetitions);
    printf("%-32s %10.2f %12.2f %9.2fx %11.2e\n", config.name, ms * 1e3,
           tflops(M, N, K, ms), tf32_ms / ms, error);
    if (best_name == nullptr || ms < best_ms) {
      best_ms = ms;
      best_name = config.name;
    }
  }

  printf("\nBest tensor-core kernel: %s\n", best_name);
  printf("  %.1f%% of cuBLAS TF32, %.1f%% of cuBLAS FP32\n",
         100.0 * tf32_ms / best_ms, 100.0 * fp32_ms / best_ms);

  CUBLAS_CHECK(cublasDestroy(g_handle));
  CUDA_CHECK(cudaFree(dA));
  CUDA_CHECK(cudaFree(dB));
  CUDA_CHECK(cudaFree(dC));
  return EXIT_SUCCESS;
}
