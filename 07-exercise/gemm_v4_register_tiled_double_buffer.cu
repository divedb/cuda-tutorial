#include <cmath>
#include <iomanip>
#include <iostream>

#include "helpers.h"

constexpr int BLOCK_M = 32;
constexpr int BLOCK_N = 32;
constexpr int BLOCK_K = 32;
constexpr int THREAD_M = 2;
constexpr int THREAD_N = 2;
constexpr int THREADS_X = BLOCK_N / THREAD_N;
constexpr int THREADS_Y = BLOCK_M / THREAD_M;

__device__ __forceinline__ void load_tiles_to_buffer(
    float a_tile[2][BLOCK_M][BLOCK_K], float b_tile[2][BLOCK_K][BLOCK_N],
    const float* A, const float* B, int M, int N, int K, int block_row,
    int block_col, int tile_k, int buffer, int thread_id, int thread_count) {
  for (int index = thread_id; index < BLOCK_M * BLOCK_K;
       index += thread_count) {
    const int row = index / BLOCK_K;
    const int col = index % BLOCK_K;
    const int global_row = block_row + row;
    const int global_col = tile_k + col;
    a_tile[buffer][row][col] = (global_row < M && global_col < K)
                                   ? A[global_row * K + global_col]
                                   : 0.0f;
  }

  for (int index = thread_id; index < BLOCK_K * BLOCK_N;
       index += thread_count) {
    const int row = index / BLOCK_N;
    const int col = index % BLOCK_N;
    const int global_row = tile_k + row;
    const int global_col = block_col + col;
    b_tile[buffer][row][col] = (global_row < K && global_col < N)
                                   ? B[global_row * N + global_col]
                                   : 0.0f;
  }
}

__global__ void gemm_register_tiled_double_buffer(const float* A,
                                                  const float* B, float* C,
                                                  int M, int N, int K) {
  __shared__ float a_tile[2][BLOCK_M][BLOCK_K];
  __shared__ float b_tile[2][BLOCK_K][BLOCK_N];

  const int thread_id = threadIdx.y * blockDim.x + threadIdx.x;
  const int thread_count = blockDim.x * blockDim.y;
  const int block_row = blockIdx.y * BLOCK_M;
  const int block_col = blockIdx.x * BLOCK_N;
  const int output_row = block_row + threadIdx.y * THREAD_M;
  const int output_col = block_col + threadIdx.x * THREAD_N;

  float accum[THREAD_M][THREAD_N] = {};

  int current_buffer = 0;
  load_tiles_to_buffer(a_tile, b_tile, A, B, M, N, K, block_row, block_col, 0,
                       current_buffer, thread_id, thread_count);
  __syncthreads();

  for (int tile_k = 0; tile_k < K; tile_k += BLOCK_K) {
    const int next_tile_k = tile_k + BLOCK_K;
    const int next_buffer = current_buffer ^ 1;

#pragma unroll
    for (int k = 0; k < BLOCK_K; ++k) {
      float a_values[THREAD_M];
      float b_values[THREAD_N];

#pragma unroll
      for (int i = 0; i < THREAD_M; ++i) {
        a_values[i] = a_tile[current_buffer][threadIdx.y * THREAD_M + i][k];
      }
#pragma unroll
      for (int j = 0; j < THREAD_N; ++j) {
        b_values[j] = b_tile[current_buffer][k][threadIdx.x * THREAD_N + j];
      }

#pragma unroll
      for (int i = 0; i < THREAD_M; ++i) {
#pragma unroll
        for (int j = 0; j < THREAD_N; ++j) {
          accum[i][j] += a_values[i] * b_values[j];
        }
      }
    }

    if (next_tile_k < K) {
      load_tiles_to_buffer(a_tile, b_tile, A, B, M, N, K, block_row, block_col,
                           next_tile_k, next_buffer, thread_id, thread_count);
      __syncthreads();
      current_buffer = next_buffer;
    }
  }

#pragma unroll
  for (int i = 0; i < THREAD_M; ++i) {
#pragma unroll
    for (int j = 0; j < THREAD_N; ++j) {
      const int row = output_row + i;
      const int col = output_col + j;
      if (row < M && col < N) {
        C[row * N + col] = accum[i][j];
      }
    }
  }
}

static void usage() {
  std::cerr << "Usage: ./gemm_v4_register_tiled_double_buffer <M> <N> <K>"
            << std::endl;
}

static void init_matrix(float* matrix, int rows, int cols) {
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < cols; ++j) {
      matrix[i * cols + j] = static_cast<float>(rand()) / RAND_MAX;
    }
  }
}

int main(int argc, char** argv) {
  if (argc != 4) {
    usage();
    return EXIT_FAILURE;
  }

  const int M = std::atoi(argv[1]);
  const int N = std::atoi(argv[2]);
  const int K = std::atoi(argv[3]);
  if (M <= 0 || N <= 0 || K <= 0) {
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
  const dim3 grid_size((N + BLOCK_N - 1) / BLOCK_N,
                       (M + BLOCK_M - 1) / BLOCK_M);
  gemm_register_tiled_double_buffer<<<grid_size, block_size>>>(dA, dB, dC, M, N,
                                                               K);
  CUDA_CHECK_LAST();

  for (int i = 0; i < M; ++i) {
    for (int j = 0; j < N; ++j) {
      float sum = 0.0f;
      for (int k = 0; k < K; ++k) {
        sum += hA[i * K + k] * hB[k * N + j];
      }
      hReference[i * N + j] = sum;
    }
  }

  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(hC, dC, M * N * sizeof(float), cudaMemcpyDeviceToHost));

  for (int i = 0; i < M; ++i) {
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
  }

  delete[] hA;
  delete[] hB;
  delete[] hC;
  delete[] hReference;
  CUDA_CHECK(cudaFree(dA));
  CUDA_CHECK(cudaFree(dB));
  CUDA_CHECK(cudaFree(dC));

  std::cout << "GEMM (v4, 2x2 register tiled, double buffered) completed "
               "successfully!"
            << std::endl;
  return EXIT_SUCCESS;
}
