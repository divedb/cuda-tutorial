#include <cmath>
#include <iomanip>
#include <iostream>

#include "helpers.h"

constexpr int TILE_SIZE = 32;

__global__ void gemm_shared_memory(const float* A, const float* B, float* C,
                                   int M, int N, int K) {
  __shared__ float a_tile[TILE_SIZE][TILE_SIZE];
  __shared__ float b_tile[TILE_SIZE][TILE_SIZE];

  const int row = blockIdx.y * TILE_SIZE + threadIdx.y;
  const int col = blockIdx.x * TILE_SIZE + threadIdx.x;
  float sum = 0.0f;

  for (int tile = 0; tile < (K + TILE_SIZE - 1) / TILE_SIZE; ++tile) {
    const int a_col = tile * TILE_SIZE + threadIdx.x;
    const int b_row = tile * TILE_SIZE + threadIdx.y;

    a_tile[threadIdx.y][threadIdx.x] =
        (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
    b_tile[threadIdx.y][threadIdx.x] =
        (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
    __syncthreads();

#pragma unroll
    for (int k = 0; k < TILE_SIZE; ++k) {
      sum += a_tile[threadIdx.y][k] * b_tile[k][threadIdx.x];
    }
    __syncthreads();
  }

  if (row < M && col < N) {
    C[row * N + col] = sum;
  }
}

static void usage() {
  std::cerr << "Usage: ./gemm_v3_shared_memory <M> <N> <K>" << std::endl;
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

  const dim3 block_size(TILE_SIZE, TILE_SIZE);
  const dim3 grid_size((N + TILE_SIZE - 1) / TILE_SIZE,
                       (M + TILE_SIZE - 1) / TILE_SIZE);
  gemm_shared_memory<<<grid_size, block_size>>>(dA, dB, dC, M, N, K);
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

  std::cout << "GEMM (v3, shared-memory tiled) completed successfully!"
            << std::endl;
  return EXIT_SUCCESS;
}
