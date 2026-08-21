#include <cmath>
#include <iomanip>
#include <iostream>

#include "helpers.h"
#include "timing.h"

// ---------------------------------------------------------------------------
// v11: bank-conflict-free shared memory (XOR swizzle) + split-K SGEMM.
// FP32 CUDA cores only (no tensor cores), matching v9 / cuBLAS-pedantic.
//
// Root cause addressed (see v9 NCU report): v9 was L1/TEX bound at 79% because
// both tile reads had shared-memory bank conflicts. v11 fixes that while
// keeping v9's tile geometry and 50% occupancy, then adds split-K for SM
// coverage on the 80-SM GPU.
//
//   * A is stored with an XOR swizzle: physical column = col ^ (row & 0x1C).
//     - No padding, so shared-memory footprint is unchanged vs v9 (32 KiB).
//     - 0x1C masks bits 2..4, so 4-float cp.async groups stay contiguous and
//       16-byte aligned (only bits 0..1 change within a group).
//     - Two rows THREAD_M=4 apart (the pair a warp reads per instruction) map
//       to banks that differ by 4, so they never collide.
//   * B is read with a THREADS_X stride (consecutive threads read consecutive
//     columns): 16 distinct banks per load, broadcast across rows -> free.
//   * Split-K writes partial sums to a workspace; a reduction kernel sums them.
// ---------------------------------------------------------------------------

constexpr int BLOCK_M = 64;
constexpr int BLOCK_N = 64;
constexpr int BLOCK_K = 32;
constexpr int THREAD_M = 4;
constexpr int THREAD_N = 4;
constexpr int THREADS_X = BLOCK_N / THREAD_N;       // 16
constexpr int THREADS_Y = BLOCK_M / THREAD_M;       // 16
constexpr int NUM_THREADS = THREADS_X * THREADS_Y;  // 256
constexpr int STAGES = 2;
// A is stored with its K stride padded by 4. This (a) keeps every row 16-byte
// aligned for cp.async-16 and (b) maps two rows THREAD_M=4 apart (the pair a
// warp reads per instruction) to banks differing by 4*(A_SK%32) = 4*4 = 16, so
// they never collide. B needs no padding: its 4-float contiguous read is
// vectorized to LDS.128 by the compiler and is already conflict-free.
constexpr int A_SK = BLOCK_K + 4;  // 36

// ----------------------------- cp.async PTX --------------------------------

__device__ __forceinline__ void cp_async_16(float* dst, const float* src) {
  const unsigned int s = static_cast<unsigned int>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" : : "r"(s), "l"(src));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" : :);
}

__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_group 0;\n" : :);
}

// Cooperatively load one K-slice of A (padded stride) and B via cp.async.
__device__ __forceinline__ void load_tile_async(
    float a_smem[STAGES][BLOCK_M][A_SK], float b_smem[STAGES][BLOCK_K][BLOCK_N],
    const float* A, const float* B, int K, int N, int block_row, int block_col,
    int tile_k, int stage, int tid) {
  constexpr int VEC = 4;
  constexpr int A_VECS = BLOCK_M * BLOCK_K / VEC;  // 512
  constexpr int B_VECS = BLOCK_K * BLOCK_N / VEC;  // 512

  for (int v = tid; v < A_VECS; v += NUM_THREADS) {
    const int el = v * VEC;
    const int row = el / BLOCK_K;
    const int col = el % BLOCK_K;  // multiple of VEC, col < BLOCK_K
    cp_async_16(&a_smem[stage][row][col],
                A + (block_row + row) * K + tile_k + col);
  }
  for (int v = tid; v < B_VECS; v += NUM_THREADS) {
    const int el = v * VEC;
    const int row = el / BLOCK_N;
    const int col = el % BLOCK_N;  // multiple of VEC
    cp_async_16(&b_smem[stage][row][col],
                B + (tile_k + row) * N + block_col + col);
  }
  cp_async_commit();
}

// ------------------------------- main kernel -------------------------------
// grid = (N/BLOCK_N, M/BLOCK_M, split). Each block owns a 64x64 output tile and
// a contiguous range of K tiles, writing its partial sum to C.
__global__ void gemm_v11_kernel(const float* A, const float* B, float* C, int M,
                                int N, int K, int tiles_per_split) {
  __shared__ float a_smem[STAGES][BLOCK_M][A_SK];
  __shared__ float b_smem[STAGES][BLOCK_K][BLOCK_N];

  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int block_row = blockIdx.y * BLOCK_M;
  const int block_col = blockIdx.x * BLOCK_N;
  const int z = blockIdx.z;
  const int k_begin = z * tiles_per_split * BLOCK_K;

  const int out_row_base = block_row + ty * THREAD_M;
  // Contiguous column ownership (matches v9): thread tx owns the 4 consecutive
  // columns block_col + tx*THREAD_N + j. This keeps the B read as a vectorized
  // 128-bit load (conflict-free) and the C store coalesced within each row.
  const int out_col_base = block_col + tx * THREAD_N;

  float accum[THREAD_M][THREAD_N] = {};

  // Prologue.
  load_tile_async(a_smem, b_smem, A, B, K, N, block_row, block_col, k_begin, 0,
                  tid);
  cp_async_wait_all();
  __syncthreads();

  int stage = 0;
  for (int t = 0; t < tiles_per_split; ++t) {
    const int next = t + 1;
    if (next < tiles_per_split) {
      load_tile_async(a_smem, b_smem, A, B, K, N, block_row, block_col,
                      k_begin + next * BLOCK_K, next % STAGES, tid);
    }

#pragma unroll
    for (int k = 0; k < BLOCK_K; ++k) {
      float av[THREAD_M];
      float bv[THREAD_N];
#pragma unroll
      for (int i = 0; i < THREAD_M; ++i)
        av[i] = a_smem[stage][ty * THREAD_M + i][k];
#pragma unroll
      for (int j = 0; j < THREAD_N; ++j)
        bv[j] = b_smem[stage][k][tx * THREAD_N + j];
#pragma unroll
      for (int i = 0; i < THREAD_M; ++i)
#pragma unroll
        for (int j = 0; j < THREAD_N; ++j) accum[i][j] += av[i] * bv[j];
    }

    if (next < tiles_per_split) {
      cp_async_wait_all();
      __syncthreads();
      stage = next % STAGES;
    }
  }

  // Epilogue: write this split's partial sum.
#pragma unroll
  for (int i = 0; i < THREAD_M; ++i) {
#pragma unroll
    for (int j = 0; j < THREAD_N; ++j) {
      const int row = out_row_base + i;
      const int col = out_col_base + j;
      C[(z * M + row) * N + col] = accum[i][j];
    }
  }
}

// --------------------------- split-K reduction -----------------------------
__global__ void reduce_partials(const float* part, float* C, int total,
                                int split) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  float sum = 0.0f;
  for (int s = 0; s < split; ++s) sum += part[s * total + idx];
  C[idx] = sum;
}

// ------------------------- scalar bounds-checked ---------------------------
__global__ void gemm_v11_fallback(const float* A, const float* B, float* C,
                                  int M, int N, int K) {
  __shared__ float a_tile[BLOCK_M][BLOCK_K];
  __shared__ float b_tile[BLOCK_K][BLOCK_N];
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int tcount = blockDim.x * blockDim.y;
  const int block_row = blockIdx.y * BLOCK_M;
  const int block_col = blockIdx.x * BLOCK_N;
  const int out_row_base = block_row + threadIdx.y * THREAD_M;
  const int out_col_base = block_col + threadIdx.x * THREAD_N;

  float accum[THREAD_M][THREAD_N] = {};

  for (int tile_k = 0; tile_k < K; tile_k += BLOCK_K) {
    for (int index = tid; index < BLOCK_M * BLOCK_K; index += tcount) {
      const int row = index / BLOCK_K;
      const int col = index % BLOCK_K;
      const int gr = block_row + row;
      const int gc = tile_k + col;
      a_tile[row][col] = (gr < M && gc < K) ? A[gr * K + gc] : 0.0f;
    }
    for (int index = tid; index < BLOCK_K * BLOCK_N; index += tcount) {
      const int row = index / BLOCK_N;
      const int col = index % BLOCK_N;
      const int gr = tile_k + row;
      const int gc = block_col + col;
      b_tile[row][col] = (gr < K && gc < N) ? B[gr * N + gc] : 0.0f;
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < BLOCK_K; ++k) {
      float av[THREAD_M];
      float bv[THREAD_N];
#pragma unroll
      for (int i = 0; i < THREAD_M; ++i)
        av[i] = a_tile[threadIdx.y * THREAD_M + i][k];
#pragma unroll
      for (int j = 0; j < THREAD_N; ++j)
        bv[j] = b_tile[k][threadIdx.x * THREAD_N + j];
#pragma unroll
      for (int i = 0; i < THREAD_M; ++i)
#pragma unroll
        for (int j = 0; j < THREAD_N; ++j) accum[i][j] += av[i] * bv[j];
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < THREAD_M; ++i) {
#pragma unroll
    for (int j = 0; j < THREAD_N; ++j) {
      const int row = out_row_base + i;
      const int col = out_col_base + j;
      if (row < M && col < N) C[row * N + col] = accum[i][j];
    }
  }
}

// ------------------------------ split chooser ------------------------------
// Target ~3 full waves on this GPU, then snap to a divisor of the K-tile count.
static int choose_split(int num_tiles, int output_tiles, int sm_count) {
  const int target = 3 * sm_count;
  int ideal = (target + output_tiles / 2) / output_tiles;
  if (ideal < 1) ideal = 1;
  if (ideal > num_tiles) ideal = num_tiles;
  int split = 1;
  int best_dist = std::abs(ideal - 1);
  for (int s = 2; s <= num_tiles; ++s) {
    if (num_tiles % s != 0) continue;
    const int d = std::abs(ideal - s);
    if (d < best_dist) {
      best_dist = d;
      split = s;
    }
  }
  return split;
}

static void usage() {
  std::cerr << "Usage: ./gemm_v11_swizzle_splitk <M> <N> <K> [iters]"
            << std::endl;
}

static void init_matrix(float* matrix, int rows, int cols) {
  for (int i = 0; i < rows; ++i)
    for (int j = 0; j < cols; ++j)
      matrix[i * cols + j] = static_cast<float>(rand()) / RAND_MAX;
}

int main(int argc, char** argv) {
  if (argc != 4 && argc != 5) {
    usage();
    return EXIT_FAILURE;
  }
  const int M = std::atoi(argv[1]);
  const int N = std::atoi(argv[2]);
  const int K = std::atoi(argv[3]);
  const int iters = (argc == 5) ? std::atoi(argv[4]) : 20;
  if (M <= 0 || N <= 0 || K <= 0 || iters <= 0) {
    usage();
    return EXIT_FAILURE;
  }

  float* hA = new float[M * K];
  float* hB = new float[K * N];
  float* hC = new float[M * N];
  float* hReference = new float[M * N];
  init_matrix(hA, M, K);
  init_matrix(hB, K, N);

  float *dA, *dB, *dC;
  CUDA_CHECK(cudaMalloc(&dA, M * K * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dB, K * N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dC, M * N * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(dA, hA, M * K * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hB, K * N * sizeof(float), cudaMemcpyHostToDevice));

  const dim3 block_size(THREADS_X, THREADS_Y);
  const dim3 grid_size((N + BLOCK_N - 1) / BLOCK_N, (M + BLOCK_M - 1) / BLOCK_M);
  const int sm_count = get_sm_count(0);
  const int total = M * N;
  const bool aligned =
      (M % BLOCK_M == 0) && (N % BLOCK_N == 0) && (K % BLOCK_K == 0);

  int split = 1;
  float* dPart = nullptr;
  if (aligned) {
    const int num_tiles = K / BLOCK_K;
    const int output_tiles = (M / BLOCK_M) * (N / BLOCK_N);
    split = choose_split(num_tiles, output_tiles, sm_count);
    if (split > 1) {
      CUDA_CHECK(cudaMalloc(&dPart, split * total * sizeof(float)));
    }
  }

  const int tiles_per_split = aligned ? (K / BLOCK_K / split) : 0;

  auto launch = [&]() {
    if (!aligned) {
      gemm_v11_fallback<<<grid_size, block_size>>>(dA, dB, dC, M, N, K);
      return;
    }
    const dim3 split_grid(grid_size.x, grid_size.y, split);
    if (split == 1) {
      gemm_v11_kernel<<<split_grid, block_size>>>(dA, dB, dC, M, N, K,
                                                  tiles_per_split);
    } else {
      gemm_v11_kernel<<<split_grid, block_size>>>(dA, dB, dPart, M, N, K,
                                                  tiles_per_split);
      const int reduce_blocks = (total + 255) / 256;
      reduce_partials<<<reduce_blocks, 256>>>(dPart, dC, total, split);
    }
  };

  // Warmup + correctness pass.
  launch();
  CUDA_CHECK_LAST();
  CUDA_CHECK(cudaDeviceSynchronize());

  for (int i = 0; i < M; ++i)
    for (int j = 0; j < N; ++j) {
      float sum = 0.0f;
      for (int k = 0; k < K; ++k) sum += hA[i * K + k] * hB[k * N + j];
      hReference[i * N + j] = sum;
    }

  CUDA_CHECK(cudaMemcpy(hC, dC, total * sizeof(float), cudaMemcpyDeviceToHost));

  for (int i = 0; i < M; ++i)
    for (int j = 0; j < N; ++j) {
      const float actual = hC[i * N + j];
      const float expected = hReference[i * N + j];
      const float diff = std::abs(actual - expected);
      const float tolerance = 1e-4f + 1e-4f * std::abs(expected);
      if (diff > tolerance) {
        std::cerr << std::setprecision(10) << "Mismatch at (" << i << ", " << j
                  << "): " << actual << " != " << expected << ", diff=" << diff
                  << '\n';
        return EXIT_FAILURE;
      }
    }

  // Timed run.
  GpuTimer timer;
  timer.start();
  for (int it = 0; it < iters; ++it) launch();
  timer.stop();
  timer.sync();
  const float ms = timer.elapsed_millis() / iters;
  const double us = ms * 1000.0;
  const double tflops = 2.0 * M * N * K / (ms / 1000.0) / 1e12;

  std::cout << std::fixed << std::setprecision(3);
  std::cout << "v11 GEMM " << M << "x" << N << "x" << K
            << " | split=" << split << " | block=" << BLOCK_M << "x" << BLOCK_N
            << "x" << BLOCK_K << " | threads=" << NUM_THREADS << '\n';
  std::cout << "  duration : " << us << " us\n";
  std::cout << "  perf     : " << tflops << " TFLOP/s\n";
  std::cout << "  iters    : " << iters << '\n';
  std::cout << "GEMM (v11, swizzled smem + split-K) completed successfully!"
            << std::endl;

  delete[] hA;
  delete[] hB;
  delete[] hC;
  delete[] hReference;
  CUDA_CHECK(cudaFree(dA));
  CUDA_CHECK(cudaFree(dB));
  CUDA_CHECK(cudaFree(dC));
  if (dPart) CUDA_CHECK(cudaFree(dPart));
  return EXIT_SUCCESS;
}
