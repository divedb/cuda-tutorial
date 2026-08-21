#include <cmath>
#include <iomanip>
#include <iostream>

#include "helpers.h"

__global__ void gemm(const float* A, const float* B, float* C, int M, int N,
                     int K) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;

  if (row < M && col < N) {
    float sum = 0.0f;

    for (int k = 0; k < K; ++k) {
      sum += A[row * K + k] * B[k * N + col];
    }

    C[row * N + col] = sum;
  }
}

static void usage() { std::cerr << "Usage: ./gemm <M> <N> <K>" << std::endl; }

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

  dim3 blockSize(16, 64);
  dim3 gridSize((N + blockSize.x - 1) / blockSize.x,
                (M + blockSize.y - 1) / blockSize.y);

  gemm<<<gridSize, blockSize>>>(dA, dB, dC, M, N, K);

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

  // Verify the result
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

  std::cout << "GEMM completed successfully!" << std::endl;

  return EXIT_SUCCESS;
}