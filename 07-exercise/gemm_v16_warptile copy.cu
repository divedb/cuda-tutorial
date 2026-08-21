// v16: warp-tiled SGEMM that reaches cuBLAS speed, benchmarked against cuBLAS
// in-process. See GEMM_V16_WARPTILE.md for measurements and analysis.
//
// The kernel adds a warp-level tile between the block tile and the thread tile,
// which is the structure cuBLAS and CUTLASS use and the thing v9-v15 lacked:
//   - a warp owns a contiguous WM x WN slab, so its 32 lanes read one
//     conflict-free 128-byte row segment of the shared B tile per step;
//   - the A tile is stored transposed, so per-thread A fragments are float4
//     loads instead of strided scalar loads;
//   - global loads and C stores are all 16-byte vector accesses;
//   - the thread fragment is split into WMITER x WNITER sub-tiles, which keeps
//     the accumulator large (high FMA/LDS ratio) without the register blowup
//     that made v10's flat 8x8 fragment spill;
//   - gemm_warptile_pipelined additionally issues the next tile's global loads
//     before the current tile's math, which is the single largest win here.
//
// This file contains three kernels and a dispatcher:
//   gemm_warptile            - the warp-tiled loop, one shared buffer, plus an
//                              optional split-K mode kept for comparison
//   gemm_warptile_pipelined  - the same loop double buffered; the fast path
//   gemm_generic             - bounds-checked, for shapes the vectorized
//                              kernel cannot address
//   sgemm_v16                - picks a tiling from the shape and handles the
//                              K remainder
//
// Usage: ./gemm_v16_warptile [M] [N] [K] [repetitions]

#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "helpers.h"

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

// Filled in from the device properties at startup; used by the launch
// heuristics to decide when a grid is large enough to fill the GPU.
static int g_sm_count = 80;

__device__ __forceinline__ float4& as_float4(float* address) {
  return *reinterpret_cast<float4*>(address);
}

__device__ __forceinline__ const float4& as_float4(const float* address) {
  return *reinterpret_cast<const float4*>(address);
}

// C = alpha * A * B + beta * C, all row-major.
// Requires M % BM == 0, N % BN == 0, K % BK == 0.
//
// With SPLIT > 1 the K loop is partitioned across gridDim.z and each slice
// accumulates into C atomically, which trades reduction traffic for a grid
// large enough to fill every SM. The caller must zero C first.
template <int BM, int BN, int BK, int WM, int WN, int WNITER, int TM, int TN,
          int NUM_THREADS, int SPLIT = 1>
__global__ void __launch_bounds__(NUM_THREADS)
    gemm_warptile(const float* __restrict__ A, const float* __restrict__ B,
                  float* __restrict__ C, int M, int N, int K, float alpha,
                  float beta) {
  // Warp decomposition of the block tile.
  constexpr int WARPS_N = BN / WN;
  constexpr int WARPS_M = BM / WM;
  static_assert(WARPS_M * WARPS_N * WARP_SIZE == NUM_THREADS,
                "block tile must be covered by exactly NUM_THREADS threads");

  // Thread decomposition of the warp tile: each warp walks WMITER x WNITER
  // sub-tiles, and inside a sub-tile each lane owns a TM x TN fragment.
  constexpr int WMITER = (WM * WN) / (WARP_SIZE * TM * TN * WNITER);
  static_assert(WMITER * WNITER * WARP_SIZE * TM * TN == WM * WN,
                "warp tile must be covered by exactly 32 lanes");
  constexpr int WSUBM = WM / WMITER;
  constexpr int WSUBN = WN / WNITER;
  static_assert(WSUBM % TM == 0 && WSUBN % TN == 0, "ragged sub-tile");
  static_assert((WSUBM / TM) * (WSUBN / TN) == WARP_SIZE, "ragged lane grid");
  static_assert(TN % 4 == 0, "vectorized epilogue needs TN % 4 == 0");
  static_assert(BK % 4 == 0 && BN % 4 == 0, "vectorized loads need 16B rows");

  const int thread_id = threadIdx.x;
  const int warp_id = thread_id / WARP_SIZE;
  const int lane_id = thread_id % WARP_SIZE;
  const int warp_row = warp_id / WARPS_N;
  const int warp_col = warp_id % WARPS_N;
  const int lane_row = lane_id / (WSUBN / TN);
  const int lane_col = lane_id % (WSUBN / TN);

  // A is kept transposed in shared memory: a_tile[k][m].
  __shared__ float a_tile[BK * BM];
  __shared__ float b_tile[BK * BN];

  A += static_cast<size_t>(blockIdx.y) * BM * K;
  B += static_cast<size_t>(blockIdx.x) * BN;
  C += static_cast<size_t>(blockIdx.y) * BM * N +
       static_cast<size_t>(blockIdx.x) * BN;

  // K range owned by this slice, in whole BK tiles. The remainder is spread
  // over the leading slices so no slice is more than one tile heavier.
  int k_length = K;
  if (SPLIT > 1) {
    const int k_tiles = K / BK;
    const int base = k_tiles / SPLIT;
    const int remainder = k_tiles % SPLIT;
    const int slice = blockIdx.z;
    const int first = slice * base + min(slice, remainder);
    k_length = (base + (slice < remainder ? 1 : 0)) * BK;
    A += first * BK;
    B += static_cast<size_t>(first) * BK * N;
  }

  // Global -> shared load assignment. Every thread moves one float4 per pass.
  constexpr int A_ROW_STRIDE = (NUM_THREADS * 4) / BK;
  constexpr int B_ROW_STRIDE = NUM_THREADS / (BN / 4);
  static_assert(BM % A_ROW_STRIDE == 0 && BK % B_ROW_STRIDE == 0,
                "tile must be an integral number of load passes");
  const int a_load_row = thread_id / (BK / 4);
  const int a_load_col = (thread_id % (BK / 4)) * 4;
  const int b_load_row = thread_id / (BN / 4);
  const int b_load_col = (thread_id % (BN / 4)) * 4;

  float accum[WMITER * TM][WNITER * TN] = {};
  float a_frag[WMITER * TM];
  float b_frag[WNITER * TN];

  for (int tile_k = 0; tile_k < k_length; tile_k += BK) {
#pragma unroll
    for (int offset = 0; offset < BM; offset += A_ROW_STRIDE) {
      const float4 value =
          as_float4(&A[(a_load_row + offset) * K + a_load_col]);
      // Transposing store: a_tile[k][m] makes the compute loop's A fragment
      // contiguous in m.
      a_tile[(a_load_col + 0) * BM + a_load_row + offset] = value.x;
      a_tile[(a_load_col + 1) * BM + a_load_row + offset] = value.y;
      a_tile[(a_load_col + 2) * BM + a_load_row + offset] = value.z;
      a_tile[(a_load_col + 3) * BM + a_load_row + offset] = value.w;
    }
#pragma unroll
    for (int offset = 0; offset < BK; offset += B_ROW_STRIDE) {
      as_float4(&b_tile[(b_load_row + offset) * BN + b_load_col]) =
          as_float4(&B[(b_load_row + offset) * N + b_load_col]);
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < BK; ++k) {
#pragma unroll
      for (int wm = 0; wm < WMITER; ++wm) {
#pragma unroll
        for (int i = 0; i < TM; i += 4) {
          as_float4(&a_frag[wm * TM + i]) = as_float4(
              &a_tile[k * BM + warp_row * WM + wm * WSUBM + lane_row * TM + i]);
        }
      }
#pragma unroll
      for (int wn = 0; wn < WNITER; ++wn) {
#pragma unroll
        for (int j = 0; j < TN; j += 4) {
          as_float4(&b_frag[wn * TN + j]) = as_float4(
              &b_tile[k * BN + warp_col * WN + wn * WSUBN + lane_col * TN + j]);
        }
      }
#pragma unroll
      for (int i = 0; i < WMITER * TM; ++i) {
#pragma unroll
        for (int j = 0; j < WNITER * TN; ++j) {
          accum[i][j] = fmaf(a_frag[i], b_frag[j], accum[i][j]);
        }
      }
    }

    A += BK;
    B += static_cast<size_t>(BK) * N;
    __syncthreads();
  }

#pragma unroll
  for (int wm = 0; wm < WMITER; ++wm) {
#pragma unroll
    for (int wn = 0; wn < WNITER; ++wn) {
      float* tile_c = C + (warp_row * WM + wm * WSUBM + lane_row * TM) * N +
                      warp_col * WN + wn * WSUBN + lane_col * TN;
#pragma unroll
      for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TN; j += 4) {
          float4 out = as_float4(&accum[wm * TM + i][wn * TN + j]);
          if (SPLIT > 1) {
            // C was zeroed by the caller; slices combine with red.global.add.
            atomicAdd(&tile_c[i * N + j + 0], alpha * out.x);
            atomicAdd(&tile_c[i * N + j + 1], alpha * out.y);
            atomicAdd(&tile_c[i * N + j + 2], alpha * out.z);
            atomicAdd(&tile_c[i * N + j + 3], alpha * out.w);
            continue;
          }
          if (beta != 0.0f) {
            const float4 previous = as_float4(&tile_c[i * N + j]);
            out.x = alpha * out.x + beta * previous.x;
            out.y = alpha * out.y + beta * previous.y;
            out.z = alpha * out.z + beta * previous.z;
            out.w = alpha * out.w + beta * previous.w;
          } else if (alpha != 1.0f) {
            out.x *= alpha;
            out.y *= alpha;
            out.z *= alpha;
            out.w *= alpha;
          }
          as_float4(&tile_c[i * N + j]) = out;
        }
      }
    }
  }
}

// Double-buffered variant: the global loads for tile t+1 are issued before the
// math for tile t and land in registers, so their latency overlaps a full tile
// of FMAs instead of stalling at a __syncthreads. Two shared buffers let the
// register->shared store happen without waiting for readers of the current
// tile, leaving one barrier per iteration instead of two.
// GROUP_M > 1 rasterizes the grid in column-major groups of GROUP_M tile rows
// instead of pure row-major. Concurrently resident blocks then cover a compact
// square-ish region of C rather than a wide stripe, so the A and B tiles they
// pull share far more L2 lines. This only matters once the grid is many waves
// deep; for small grids it is a no-op.
template <int BM, int BN, int BK, int WM, int WN, int WNITER, int TM, int TN,
          int NUM_THREADS, int GROUP_M = 1>
__global__ void __launch_bounds__(NUM_THREADS, 2)
    gemm_warptile_pipelined(const float* __restrict__ A,
                            const float* __restrict__ B, float* __restrict__ C,
                            int M, int N, int K, float alpha, float beta,
                            int k_len) {
  // K is the row stride of A; k_len is how much of it this launch consumes, so
  // a caller can hand the tile-aligned head of K to this kernel and clean up
  // the remainder elsewhere.
  constexpr int WARPS_N = BN / WN;
  constexpr int WARPS_M = BM / WM;
  static_assert(WARPS_M * WARPS_N * WARP_SIZE == NUM_THREADS, "");
  constexpr int WMITER = (WM * WN) / (WARP_SIZE * TM * TN * WNITER);
  static_assert(WMITER * WNITER * WARP_SIZE * TM * TN == WM * WN, "");
  constexpr int WSUBM = WM / WMITER;
  constexpr int WSUBN = WN / WNITER;
  static_assert((WSUBM / TM) * (WSUBN / TN) == WARP_SIZE, "");
  static_assert(TN % 4 == 0 && BK % 4 == 0 && BN % 4 == 0, "");

  constexpr int A_ROW_STRIDE = (NUM_THREADS * 4) / BK;
  constexpr int B_ROW_STRIDE = NUM_THREADS / (BN / 4);
  constexpr int A_PASSES = BM / A_ROW_STRIDE;
  constexpr int B_PASSES = BK / B_ROW_STRIDE;
  static_assert(A_PASSES * A_ROW_STRIDE == BM && B_PASSES * B_ROW_STRIDE == BK,
                "");

  const int thread_id = threadIdx.x;
  const int warp_id = thread_id / WARP_SIZE;
  const int lane_id = thread_id % WARP_SIZE;
  const int warp_row = warp_id / WARPS_N;
  const int warp_col = warp_id % WARPS_N;
  const int lane_row = lane_id / (WSUBN / TN);
  const int lane_col = lane_id % (WSUBN / TN);

  __shared__ float a_tile[2][BK * BM];
  __shared__ float b_tile[2][BK * BN];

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

  // A trailing tile that would hang off the right or bottom edge is slid back
  // so it ends exactly at the matrix edge. Every load then stays in bounds and
  // fully vectorized -- no predication in the inner loop -- at the cost of
  // recomputing the overlap with the previous tile. The epilogue drops the
  // duplicated part, so each output is still written exactly once.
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

  float accum[WMITER * TM][WNITER * TN] = {};
  float a_frag[WMITER * TM];
  float b_frag[WNITER * TN];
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

  int buffer = 0;
#pragma unroll
  for (int p = 0; p < A_PASSES; ++p) {
    const int row = a_load_row + p * A_ROW_STRIDE;
    a_tile[0][(a_load_col + 0) * BM + row] = a_stage[p].x;
    a_tile[0][(a_load_col + 1) * BM + row] = a_stage[p].y;
    a_tile[0][(a_load_col + 2) * BM + row] = a_stage[p].z;
    a_tile[0][(a_load_col + 3) * BM + row] = a_stage[p].w;
  }
#pragma unroll
  for (int p = 0; p < B_PASSES; ++p) {
    as_float4(&b_tile[0][(b_load_row + p * B_ROW_STRIDE) * BN + b_load_col]) =
        b_stage[p];
  }
  __syncthreads();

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
    for (int k = 0; k < BK; ++k) {
#pragma unroll
      for (int wm = 0; wm < WMITER; ++wm) {
#pragma unroll
        for (int i = 0; i < TM; i += 4) {
          as_float4(&a_frag[wm * TM + i]) =
              as_float4(&a_tile[buffer][k * BM + warp_row * WM + wm * WSUBM +
                                        lane_row * TM + i]);
        }
      }
#pragma unroll
      for (int wn = 0; wn < WNITER; ++wn) {
#pragma unroll
        for (int j = 0; j < TN; j += 4) {
          as_float4(&b_frag[wn * TN + j]) =
              as_float4(&b_tile[buffer][k * BN + warp_col * WN + wn * WSUBN +
                                        lane_col * TN + j]);
        }
      }
#pragma unroll
      for (int i = 0; i < WMITER * TM; ++i) {
#pragma unroll
        for (int j = 0; j < WNITER * TN; ++j) {
          accum[i][j] = fmaf(a_frag[i], b_frag[j], accum[i][j]);
        }
      }
    }

    if (has_next) {
      A += BK;
      B += static_cast<size_t>(BK) * N;
      const int next_buffer = buffer ^ 1;
#pragma unroll
      for (int p = 0; p < A_PASSES; ++p) {
        const int row = a_load_row + p * A_ROW_STRIDE;
        a_tile[next_buffer][(a_load_col + 0) * BM + row] = a_stage[p].x;
        a_tile[next_buffer][(a_load_col + 1) * BM + row] = a_stage[p].y;
        a_tile[next_buffer][(a_load_col + 2) * BM + row] = a_stage[p].z;
        a_tile[next_buffer][(a_load_col + 3) * BM + row] = a_stage[p].w;
      }
#pragma unroll
      for (int p = 0; p < B_PASSES; ++p) {
        as_float4(&b_tile[next_buffer][(b_load_row + p * B_ROW_STRIDE) * BN +
                                       b_load_col]) = b_stage[p];
      }
      __syncthreads();
      buffer = next_buffer;
    }
  }

#pragma unroll
  for (int wm = 0; wm < WMITER; ++wm) {
#pragma unroll
    for (int wn = 0; wn < WNITER; ++wn) {
      const int local_row = warp_row * WM + wm * WSUBM + lane_row * TM;
      const int local_col = warp_col * WN + wn * WSUBN + lane_col * TN;
      float* tile_c = C + local_row * N + local_col;

      if (clamped) {
        // Overlap region: another block owns these outputs and computes the
        // identical values, so skip them instead of racing to store them.
#pragma unroll
        for (int i = 0; i < TM; ++i) {
          if (origin_m + local_row + i < own_m) {
            continue;
          }
#pragma unroll
          for (int j = 0; j < TN; ++j) {
            if (origin_n + local_col + j < own_n) {
              continue;
            }
            float* target = &tile_c[i * N + j];
            const float value = accum[wm * TM + i][wn * TN + j];
            *target =
                beta != 0.0f ? alpha * value + beta * *target : alpha * value;
          }
        }
        continue;
      }

#pragma unroll
      for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TN; j += 4) {
          float4 out = as_float4(&accum[wm * TM + i][wn * TN + j]);
          if (beta != 0.0f) {
            const float4 previous = as_float4(&tile_c[i * N + j]);
            out.x = alpha * out.x + beta * previous.x;
            out.y = alpha * out.y + beta * previous.y;
            out.z = alpha * out.z + beta * previous.z;
            out.w = alpha * out.w + beta * previous.w;
          } else if (alpha != 1.0f) {
            out.x *= alpha;
            out.y *= alpha;
            out.z *= alpha;
            out.w *= alpha;
          }
          as_float4(&tile_c[i * N + j]) = out;
        }
      }
    }
  }
}

// Bounds-checked kernel over an arbitrary sub-rectangle of C and sub-range of
// K. The dispatcher uses it only for the edge strips the vectorized kernel
// cannot tile, so its lower throughput applies to a small slice of the work.
// 64x64x16 block tile, 4x4 register tile, 256 threads.
template <int BM, int BN, int BK, int TM, int TN, int NUM_THREADS>
__global__ void gemm_generic(const float* __restrict__ A,
                             const float* __restrict__ B, float* __restrict__ C,
                             int M, int N, int K, float alpha, float beta,
                             int row0, int col0, int rows, int cols, int k0,
                             int k_len) {
  static_assert(BM * BN == NUM_THREADS * TM * TN, "ragged thread mapping");
  __shared__ float a_tile[BM][BK];
  __shared__ float b_tile[BK][BN];

  // Re-base onto the region; everything below is region-local with the
  // original row strides.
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
  // Edge strips are thin: a 64x64 tile would leave only a handful of blocks and
  // most SMs idle, so switch to a 32x32 tile whenever the coarse tiling would
  // not fill the device. The smaller tile has worse reuse but four times the
  // parallelism, which dominates for these shapes.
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

template <int BM, int BN, int BK, int WM, int WN, int WNITER, int TM, int TN,
          int NUM_THREADS>
void launch_warptile(const float* A, const float* B, float* C, int M, int N,
                     int K, float alpha, float beta) {
  const dim3 grid(N / BN, M / BM);
  gemm_warptile<BM, BN, BK, WM, WN, WNITER, TM, TN, NUM_THREADS>
      <<<grid, NUM_THREADS>>>(A, B, C, M, N, K, alpha, beta);
}

// The vectorized kernel covers all of C thanks to the clamped edge tiles, so
// the only thing left over is the K tail: K is a reduction, and a tile there
// cannot be sled back without double-counting. That remainder (fewer than BK
// steps over the whole of C) is accumulated afterwards with beta = 1.
// Requires M >= BM, N >= BN, K >= BK, and N, K multiples of four.
template <int BM, int BN, int BK, int WM, int WN, int WNITER, int TM, int TN,
          int NUM_THREADS, int GROUP_M>
void launch_pipelined_any(const float* A, const float* B, float* C, int M,
                          int N, int K, float alpha, float beta) {
  const int aligned_k = (K / BK) * BK;
  const dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  gemm_warptile_pipelined<BM, BN, BK, WM, WN, WNITER, TM, TN, NUM_THREADS,
                          GROUP_M>
      <<<grid, NUM_THREADS>>>(A, B, C, M, N, K, alpha, beta, aligned_k);
  launch_generic_region(A, B, C, M, N, K, alpha, 1.0f, 0, 0, M, N, aligned_k,
                        K - aligned_k);
}

template <int BM, int BN, int BK, int WM, int WN, int WNITER, int TM, int TN,
          int NUM_THREADS, int GROUP_M = 1>
void launch_pipelined(const float* A, const float* B, float* C, int M, int N,
                      int K, float alpha, float beta) {
  const dim3 grid(N / BN, M / BM);
  gemm_warptile_pipelined<BM, BN, BK, WM, WN, WNITER, TM, TN, NUM_THREADS,
                          GROUP_M>
      <<<grid, NUM_THREADS>>>(A, B, C, M, N, K, alpha, beta, K);
}

template <int BM, int BN, int BK, int WM, int WN, int WNITER, int TM, int TN,
          int NUM_THREADS, int SPLIT>
void launch_warptile_splitk(const float* A, const float* B, float* C, int M,
                            int N, int K, float alpha, float beta) {
  const dim3 grid(N / BN, M / BM, SPLIT);
  CUDA_CHECK(cudaMemsetAsync(C, 0, static_cast<size_t>(M) * N * sizeof(float)));
  gemm_warptile<BM, BN, BK, WM, WN, WNITER, TM, TN, NUM_THREADS, SPLIT>
      <<<grid, NUM_THREADS>>>(A, B, C, M, N, K, alpha, beta);
}

template <int BM, int BN, int BK>
bool fits_warptile(int M, int N, int K) {
  return M % BM == 0 && N % BN == 0 && K % BK == 0;
}

template <int BM, int BN, int BK, int SPLIT>
bool fits_splitk(int M, int N, int K) {
  return M % BM == 0 && N % BN == 0 && K % BK == 0 && K / BK >= SPLIT;
}

void launch_generic(const float* A, const float* B, float* C, int M, int N,
                    int K, float alpha, float beta) {
  launch_generic_region(A, B, C, M, N, K, alpha, beta, 0, 0, M, N, 0, K);
}

bool fits_any(int, int, int) { return true; }

// Entry point. The tiling choice trades arithmetic intensity against
// parallelism: a 128x128 tile has the best compute-to-load ratio but yields
// four times fewer blocks than a 64x64 one, so it only pays once the grid is
// deep enough to keep every SM busy for many waves. Shapes the vectorized
// kernel cannot address at all fall through to the bounds-checked kernel.
void sgemm_v16(const float* A, const float* B, float* C, int M, int N, int K,
               float alpha, float beta) {
  // The vectorized kernel issues 16-byte loads and stores at row starts, so
  // the row strides of A (K) and B/C (N) must be multiples of four floats.
  const bool vectorizable = (N % 4 == 0) && (K % 4 == 0) && K >= 16;

  if (vectorizable) {
    const long tiles_128x128 =
        static_cast<long>((M + 127) / 128) * ((N + 127) / 128);
    const long tiles_128x64 =
        static_cast<long>((M + 127) / 128) * ((N + 63) / 64);

    if (M >= 128 && N >= 128 && tiles_128x128 >= 12L * g_sm_count) {
      launch_pipelined_any<128, 128, 16, 64, 32, 2, 4, 8, 256, 8>(
          A, B, C, M, N, K, alpha, beta);
      return;
    }
    if (M >= 128 && N >= 64 && tiles_128x64 >= g_sm_count) {
      launch_pipelined_any<128, 64, 16, 64, 32, 2, 8, 4, 128, 8>(
          A, B, C, M, N, K, alpha, beta);
      return;
    }
    if (M >= 64 && N >= 64) {
      launch_pipelined_any<64, 64, 16, 32, 32, 2, 4, 4, 128, 1>(A, B, C, M, N,
                                                                K, alpha, beta);
      return;
    }
  }

  launch_generic_region(A, B, C, M, N, K, alpha, beta, 0, 0, M, N, 0, K);
}

// Candidate tilings. Small block tiles produce more blocks, which matters on
// this 80-SM device for problems near 1024; large tiles win once the grid is
// several waves deep.
static const Config kConfigs[] = {
    {"v16 auto-dispatch (any shape)", sgemm_v16, fits_any},
    {"128x128x16 w64x64 t8x4 (128t)",
     launch_warptile<128, 128, 16, 64, 64, 4, 8, 4, 128>,
     fits_warptile<128, 128, 16>},
    {"128x128x8  w64x64 t8x4 (128t)",
     launch_warptile<128, 128, 8, 64, 64, 4, 8, 4, 128>,
     fits_warptile<128, 128, 8>},
    {"128x128x16 w64x32 t8x4 (256t)",
     launch_warptile<128, 128, 16, 64, 32, 2, 8, 4, 256>,
     fits_warptile<128, 128, 16>},
    {"128x128x32 w64x32 t8x4 (256t)",
     launch_warptile<128, 128, 32, 64, 32, 2, 8, 4, 256>,
     fits_warptile<128, 128, 32>},
    {"128x128x16 w64x32 t8x8 (256t)",
     launch_warptile<128, 128, 16, 64, 32, 1, 8, 8, 256>,
     fits_warptile<128, 128, 16>},
    {"128x128x16 w64x32 t4x8 (256t)",
     launch_warptile<128, 128, 16, 64, 32, 2, 4, 8, 256>,
     fits_warptile<128, 128, 16>},
    {"128x128x16 w32x32 t4x4 (512t)",
     launch_warptile<128, 128, 16, 32, 32, 2, 4, 4, 512>,
     fits_warptile<128, 128, 16>},
    {"256x128x16 w64x64 t8x4 (256t)",
     launch_warptile<256, 128, 16, 64, 64, 4, 8, 4, 256>,
     fits_warptile<256, 128, 16>},
    {"128x128x16 w64x32 t8x4 (256t) pipe",
     launch_pipelined<128, 128, 16, 64, 32, 2, 8, 4, 256>,
     fits_warptile<128, 128, 16>},
    {"128x128x8  w64x32 t8x4 (256t) pipe",
     launch_pipelined<128, 128, 8, 64, 32, 2, 8, 4, 256>,
     fits_warptile<128, 128, 8>},
    {"128x64x16  w64x32 t8x4 (128t) pipe",
     launch_pipelined<128, 64, 16, 64, 32, 2, 8, 4, 128>,
     fits_warptile<128, 64, 16>},
    {"64x128x16  w32x64 t4x4 (128t) pipe",
     launch_pipelined<64, 128, 16, 32, 64, 4, 4, 4, 128>,
     fits_warptile<64, 128, 16>},
    {"128x64x32  w64x32 t8x4 (128t) pipe",
     launch_pipelined<128, 64, 32, 64, 32, 2, 8, 4, 128>,
     fits_warptile<128, 64, 32>},
    {"128x64x8   w64x32 t8x4 (128t) pipe",
     launch_pipelined<128, 64, 8, 64, 32, 2, 8, 4, 128>,
     fits_warptile<128, 64, 8>},
    {"128x64x16  w32x32 t4x4 (256t) pipe",
     launch_pipelined<128, 64, 16, 32, 32, 2, 4, 4, 256>,
     fits_warptile<128, 64, 16>},
    {"128x128x16 w64x32 t4x8 (256t) pipe",
     launch_pipelined<128, 128, 16, 64, 32, 2, 4, 8, 256>,
     fits_warptile<128, 128, 16>},
    {"128x64x16  t8x4 (128t) pipe swz8",
     launch_pipelined<128, 64, 16, 64, 32, 2, 8, 4, 128, 8>,
     fits_warptile<128, 64, 16>},
    {"128x128x16 t4x8 (256t) pipe swz8",
     launch_pipelined<128, 128, 16, 64, 32, 2, 4, 8, 256, 8>,
     fits_warptile<128, 128, 16>},
    {"128x128x8  t8x4 (256t) pipe swz8",
     launch_pipelined<128, 128, 8, 64, 32, 2, 8, 4, 256, 8>,
     fits_warptile<128, 128, 8>},
    {"128x128x8  w64x32 t4x8 (256t) pipe",
     launch_pipelined<128, 128, 8, 64, 32, 2, 4, 8, 256>,
     fits_warptile<128, 128, 8>},
    {"128x128x16 w32x64 t4x8 (256t) pipe",
     launch_pipelined<128, 128, 16, 32, 64, 2, 4, 8, 256>,
     fits_warptile<128, 128, 16>},
    {"64x64x16   w32x32 t4x4 (128t) pipe",
     launch_pipelined<64, 64, 16, 32, 32, 2, 4, 4, 128>,
     fits_warptile<64, 64, 16>},
    {"64x64x32   w32x32 t4x4 (128t) pipe",
     launch_pipelined<64, 64, 32, 32, 32, 2, 4, 4, 128>,
     fits_warptile<64, 64, 32>},
    {"128x128x16 t8x4 (256t) split-K 2",
     launch_warptile_splitk<128, 128, 16, 64, 32, 2, 8, 4, 256, 2>,
     fits_splitk<128, 128, 16, 2>},
    {"128x128x16 t8x4 (256t) split-K 3",
     launch_warptile_splitk<128, 128, 16, 64, 32, 2, 8, 4, 256, 3>,
     fits_splitk<128, 128, 16, 3>},
    {"128x128x16 t8x4 (256t) split-K 5",
     launch_warptile_splitk<128, 128, 16, 64, 32, 2, 8, 4, 256, 5>,
     fits_splitk<128, 128, 16, 5>},
    {"128x64x16  w64x32 t8x4 (128t)",
     launch_warptile<128, 64, 16, 64, 32, 2, 8, 4, 128>,
     fits_warptile<128, 64, 16>},
    {"128x64x16  w32x32 t4x4 (256t)",
     launch_warptile<128, 64, 16, 32, 32, 2, 4, 4, 256>,
     fits_warptile<128, 64, 16>},
    {"64x128x16  w32x64 t4x4 (128t)",
     launch_warptile<64, 128, 16, 32, 64, 4, 4, 4, 128>,
     fits_warptile<64, 128, 16>},
    {"64x64x16   w32x32 t4x4 (128t)",
     launch_warptile<64, 64, 16, 32, 32, 2, 4, 4, 128>,
     fits_warptile<64, 64, 16>},
    {"generic (bounds-checked)", launch_generic, fits_any},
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

  // Clocks on this part drift enough between runs that a single timed batch is
  // not reproducible; take the best of several rounds instead.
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

static double tflops(int M, int N, int K, float milliseconds) {
  return 2.0 * M * N * K / (milliseconds * 1e-3) / 1e12;
}

// Compares against the cuBLAS result. The kernels sum K terms in a different
// order than cuBLAS does, so exact equality is not expected; the bound scales
// with sqrt(K), the growth of rounding error in a length-K dot product.
static bool matches(const std::vector<float>& actual,
                    const std::vector<float>& expected, int K,
                    double* max_relative) {
  const double tolerance = 1e-6 * std::sqrt(static_cast<double>(K)) * 4.0;
  double worst = 0.0;
  size_t worst_index = 0;
  for (size_t i = 0; i < actual.size(); ++i) {
    const double scale =
        std::max(1.0, std::fabs(static_cast<double>(expected[i])));
    const double relative = std::fabs(actual[i] - expected[i]) / scale;
    if (relative > worst) {
      worst = relative;
      worst_index = i;
    }
  }
  *max_relative = worst;
  if (worst > tolerance) {
    fprintf(stderr, "  mismatch at %zu: %.7g != %.7g (relative %.3g > %.3g)\n",
            worst_index, actual[worst_index], expected[worst_index], worst,
            tolerance);
    return false;
  }
  return true;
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
  printf("Problem: C[%d x %d] = A[%d x %d] * B[%d x %d], %d repetitions\n\n", M,
         N, M, K, K, N, repetitions);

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

  // cuBLAS result is the reference for correctness.
  std::vector<float> reference(static_cast<size_t>(M) * N);
  launch_cublas(dA, dB, dC, M, N, K, 1.0f, 0.0f);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(reference.data(), dC, reference.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));

  const float cublas_ms =
      time_kernel(launch_cublas, dA, dB, dC, M, N, K, repetitions);
  printf("%-32s %10s %12s %10s %11s\n", "kernel", "time (us)", "TFLOP/s",
         "vs cuBLAS", "max rel err");
  printf("%-32s %10.2f %12.2f %9s %11s\n", "cuBLAS SGEMM", cublas_ms * 1e3,
         tflops(M, N, K, cublas_ms), "1.00x", "reference");

  std::vector<float> result(static_cast<size_t>(M) * N);
  float best_ms = 0.0f;
  const char* best_name = nullptr;

  for (int i = 0; i < kConfigCount; ++i) {
    const Config& config = kConfigs[i];
    if (!config.fits(M, N, K)) {
      printf("%-32s %10s %12s %10s %11s\n", config.name, "-", "-", "shape n/a",
             "-");
      continue;
    }

    // Zeroing first means a missing or skipped store shows up as a mismatch
    // rather than as a leftover value from the previous kernel.
    CUDA_CHECK(cudaMemset(dC, 0, result.size() * sizeof(float)));
    config.launch(dA, dB, dC, M, N, K, 1.0f, 0.0f);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaMemcpy(result.data(), dC, result.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    double max_relative = 0.0;
    if (!matches(result, reference, K, &max_relative)) {
      printf("%-32s %10s %12s %10s %11.2e\n", config.name, "-", "-", "FAILED",
             max_relative);
      continue;
    }

    const float ms =
        time_kernel(config.launch, dA, dB, dC, M, N, K, repetitions);
    printf("%-32s %10.2f %12.2f %9.2fx %11.2e\n", config.name, ms * 1e3,
           tflops(M, N, K, ms), cublas_ms / ms, max_relative);
    if (best_name == nullptr || ms < best_ms) {
      best_ms = ms;
      best_name = config.name;
    }
  }

  printf("\nBest custom kernel: %s at %.1f%% of cuBLAS\n", best_name,
         100.0 * cublas_ms / best_ms);

  CUBLAS_CHECK(cublasDestroy(g_handle));
  CUDA_CHECK(cudaFree(dA));
  CUDA_CHECK(cudaFree(dB));
  CUDA_CHECK(cudaFree(dC));
  return EXIT_SUCCESS;
}
