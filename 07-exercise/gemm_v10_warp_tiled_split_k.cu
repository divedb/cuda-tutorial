#include <cmath>
#include <iomanip>
#include <iostream>

#include "helpers.h"

constexpr int BLOCK_M = 128;
constexpr int BLOCK_N = 64;
constexpr int BLOCK_K = 8;
constexpr int THREAD_M = 8;
constexpr int THREAD_N = 8;
constexpr int THREADS_X = BLOCK_N / THREAD_N;
constexpr int THREADS_Y = BLOCK_M / THREAD_M;
constexpr int SPLIT_K = 4;

__global__ void gemm_register_tiled_fallback(const float* A, const float* B,
                                             float* C, int M, int N, int K) {
  __shared__ float a_tile[BLOCK_M][BLOCK_K];
  __shared__ float b_tile[BLOCK_K][BLOCK_N];

  const int thread_id = threadIdx.y * blockDim.x + threadIdx.x;
  const int thread_count = blockDim.x * blockDim.y;
  const int block_row = blockIdx.y * BLOCK_M;
  const int block_col = blockIdx.x * BLOCK_N;
  const int output_row = block_row + threadIdx.y * THREAD_M;
  const int output_col = block_col + threadIdx.x * THREAD_N;

  float accum[THREAD_M][THREAD_N] = {};

  for (int tile_k = 0; tile_k < K; tile_k += BLOCK_K) {
    for (int index = thread_id; index < BLOCK_M * BLOCK_K;
         index += thread_count) {
      const int row = index / BLOCK_K;
      const int col = index % BLOCK_K;
      const int global_row = block_row + row;
      const int global_col = tile_k + col;
      a_tile[row][col] = (global_row < M && global_col < K)
                             ? A[global_row * K + global_col]
                             : 0.0f;
    }

    for (int index = thread_id; index < BLOCK_K * BLOCK_N;
         index += thread_count) {
      const int row = index / BLOCK_N;
      const int col = index % BLOCK_N;
      const int global_row = tile_k + row;
      const int global_col = block_col + col;
      b_tile[row][col] = (global_row < K && global_col < N)
                             ? B[global_row * N + global_col]
                             : 0.0f;
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < BLOCK_K; ++k) {
      float a_values[THREAD_M];
      float b_values[THREAD_N];

#pragma unroll
      for (int i = 0; i < THREAD_M; ++i) {
        a_values[i] = a_tile[threadIdx.y * THREAD_M + i][k];
      }
#pragma unroll
      for (int j = 0; j < THREAD_N; ++j) {
        b_values[j] = b_tile[k][threadIdx.x * THREAD_N + j];
      }

#pragma unroll
      for (int i = 0; i < THREAD_M; ++i) {
#pragma unroll
        for (int j = 0; j < THREAD_N; ++j) {
          accum[i][j] += a_values[i] * b_values[j];
        }
      }
    }
    __syncthreads();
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

__device__ __forceinline__ void copy_async_16(float* destination,
                                              const float* source) {
  const unsigned int shared_address =
      static_cast<unsigned int>(__cvta_generic_to_shared(destination));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" : :
               "r"(shared_address), "l"(source));
}

__device__ __forceinline__ void async_commit() {
  asm volatile("cp.async.commit_group;\n" : :);
}

__device__ __forceinline__ void async_wait() {
  asm volatile("cp.async.wait_group 0;\n" : :);
}

__device__ __forceinline__ void load_async_tiles(
    float a_tile[2][BLOCK_M][BLOCK_K],
    float b_tile[2][BLOCK_K][BLOCK_N], const float* A, const float* B, int K,
    int N, int block_row, int block_col, int tile_k, int buffer,
    int thread_id) {
  constexpr int VECTOR_WIDTH = 4;
  constexpr int A_VECTORS = BLOCK_M * BLOCK_K / VECTOR_WIDTH;
  constexpr int B_VECTORS = BLOCK_K * BLOCK_N / VECTOR_WIDTH;
  constexpr int THREAD_COUNT = THREADS_X * THREADS_Y;

  for (int vector_index = thread_id; vector_index < A_VECTORS;
       vector_index += THREAD_COUNT) {
    const int element = vector_index * VECTOR_WIDTH;
    const int row = element / BLOCK_K;
    const int col = element % BLOCK_K;
    copy_async_16(&a_tile[buffer][row][col],
                  &A[(block_row + row) * K + tile_k + col]);
  }

  for (int vector_index = thread_id; vector_index < B_VECTORS;
       vector_index += THREAD_COUNT) {
    const int element = vector_index * VECTOR_WIDTH;
    const int row = element / BLOCK_N;
    const int col = element % BLOCK_N;
    copy_async_16(&b_tile[buffer][row][col],
                  &B[(tile_k + row) * N + block_col + col]);
  }
  async_commit();
}

__global__ void gemm_cp_async(const float* A, const float* B, float* C, int M,
                              int N, int K) {
  __shared__ float a_tile[2][BLOCK_M][BLOCK_K];
  __shared__ float b_tile[2][BLOCK_K][BLOCK_N];

  const int thread_id = threadIdx.y * blockDim.x + threadIdx.x;
  const int block_row = blockIdx.y * BLOCK_M;
  const int block_col = blockIdx.x * BLOCK_N;
  const int output_row = block_row + threadIdx.y * THREAD_M;
  const int output_col = block_col + threadIdx.x * THREAD_N;
  const int tiles_per_slice = (K / BLOCK_K) / SPLIT_K;
  const int slice_begin = blockIdx.z * tiles_per_slice * BLOCK_K;
  const int slice_end = slice_begin + tiles_per_slice * BLOCK_K;
  float* partial_c = C + static_cast<size_t>(blockIdx.z) * M * N;
  float accum[THREAD_M][THREAD_N] = {};

  load_async_tiles(a_tile, b_tile, A, B, K, N, block_row, block_col,
                   slice_begin, 0, thread_id);
  async_wait();
  __syncthreads();

  int buffer = 0;
  for (int tile_k = slice_begin; tile_k < slice_end; tile_k += BLOCK_K) {
    const int next_tile_k = tile_k + BLOCK_K;
    if (next_tile_k < slice_end) {
      load_async_tiles(a_tile, b_tile, A, B, K, N, block_row, block_col,
                       next_tile_k, buffer ^ 1, thread_id);
    }

#pragma unroll
    for (int k = 0; k < BLOCK_K; ++k) {
      float a_values[THREAD_M];
      float b_values[THREAD_N];
#pragma unroll
      for (int i = 0; i < THREAD_M; ++i) {
        a_values[i] = a_tile[buffer][threadIdx.y * THREAD_M + i][k];
      }
#pragma unroll
      for (int j = 0; j < THREAD_N; ++j) {
        b_values[j] = b_tile[buffer][k][threadIdx.x * THREAD_N + j];
      }
#pragma unroll
      for (int i = 0; i < THREAD_M; ++i) {
#pragma unroll
        for (int j = 0; j < THREAD_N; ++j) {
          accum[i][j] += a_values[i] * b_values[j];
        }
      }
    }

    if (next_tile_k < slice_end) {
      async_wait();
      __syncthreads();
      buffer ^= 1;
    }
  }

#pragma unroll
  for (int i = 0; i < THREAD_M; ++i) {
#pragma unroll
    for (int j = 0; j < THREAD_N; ++j) {
      partial_c[(output_row + i) * N + output_col + j] = accum[i][j];
    }
  }
}

__global__ void reduce_split_k(const float* partial_c, float* C, int elements) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < elements) {
    float sum = 0.0f;
#pragma unroll
    for (int slice = 0; slice < SPLIT_K; ++slice) {
      sum += partial_c[static_cast<size_t>(slice) * elements + index];
    }
    C[index] = sum;
  }
}

static void usage() {
  std::cerr << "Usage: ./gemm_v10_warp_tiled_split_k <M> <N> <K>"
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

  float *dA, *dB, *dC, *dPartial;
  CUDA_CHECK(cudaMalloc(&dA, M * K * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dB, K * N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dC, M * N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dPartial, static_cast<size_t>(SPLIT_K) * M * N *
                                       sizeof(float)));
  CUDA_CHECK(cudaMemcpy(dA, hA, M * K * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hB, K * N * sizeof(float), cudaMemcpyHostToDevice));

  const dim3 block_size(THREADS_X, THREADS_Y);
  dim3 grid_size((N + BLOCK_N - 1) / BLOCK_N,
                 (M + BLOCK_M - 1) / BLOCK_M);
  const bool complete_tiles = M % BLOCK_M == 0 && N % BLOCK_N == 0 &&
                              K % (BLOCK_K * SPLIT_K) == 0;
  if (complete_tiles) {
    grid_size.z = SPLIT_K;
    gemm_cp_async<<<grid_size, block_size>>>(dA, dB, dPartial, M, N, K);
    CUDA_CHECK_LAST();
    constexpr int REDUCE_THREADS = 256;
    const int elements = M * N;
    reduce_split_k<<<(elements + REDUCE_THREADS - 1) / REDUCE_THREADS,
                     REDUCE_THREADS>>>(dPartial, dC, elements);
  } else {
    gemm_register_tiled_fallback<<<grid_size, block_size>>>(dA, dB, dC, M, N,
                                                            K);
  }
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
                  << "): " << actual << " != " << expected << ", diff="
                  << diff << '\n';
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
  CUDA_CHECK(cudaFree(dPartial));

  std::cout << "GEMM (v10, 8x8 warp tile, split-K) completed successfully!"
            << std::endl;
  return EXIT_SUCCESS;
}
