#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "helpers.h"

// Naive row-major matrix multiplication: C[M, N] = A[M, K] * B[K, N].
// Each CUDA thread computes one element of C.
__global__ void gemm_v1(const float* A, const float* B, float* C, int M, int N,
                        int K) {
  // PUZZLE 1: map this thread to one output row and column.
  int row = blockDim.y * blockIdx.y + threadIdx.y;
  int col = blockDim.x * blockIdx.x + threadIdx.x;

  // PUZZLE 2: prevent threads outside the matrix from accessing memory.
  if (row >= M || col >= N) {
    return;
  }

  float sum = 0.0f;
  for (int k = 0; k < K; ++k) {
    // PUZZLE 3: replace the zero indices with the row-major indices for
    // A[row, k] and B[k, col].
    sum += A[row * K + k] * B[k * N + col];
  }

  C[row * N + col] = sum;
}

int main(int argc, char** argv) {
  if (argc != 4) {
    std::fprintf(stderr, "Usage: %s M N K\n", argv[0]);
    return 1;
  }

  const int M = std::atoi(argv[1]);
  const int N = std::atoi(argv[2]);
  const int K = std::atoi(argv[3]);
  if (M <= 0 || N <= 0 || K <= 0) {
    std::fprintf(stderr, "M, N, and K must be positive integers.\n");
    return 1;
  }

  const size_t a_elements = static_cast<size_t>(M) * K;
  const size_t b_elements = static_cast<size_t>(K) * N;
  const size_t c_elements = static_cast<size_t>(M) * N;
  std::vector<float> h_A(a_elements);
  std::vector<float> h_B(b_elements);
  std::vector<float> h_C(c_elements, 0.0f);

  for (size_t i = 0; i < a_elements; ++i) {
    h_A[i] = static_cast<float>(i + 1);
  }
  for (size_t i = 0; i < b_elements; ++i) {
    h_B[i] = static_cast<float>(i + 1);
  }

  float* d_A = nullptr;
  float* d_B = nullptr;
  float* d_C = nullptr;

  CUDA_CHECK(cudaMalloc(&d_A, h_A.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_B, h_B.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_C, h_C.size() * sizeof(float)));

  CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), h_A.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), h_B.size() * sizeof(float),
                        cudaMemcpyHostToDevice));

  dim3 block(16, 16);
  dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
  gemm_v1<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
  CUDA_CHECK(cudaGetLastError());

  CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, h_C.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));

  bool correct = true;
  double max_absolute_error = 0.0;
  double max_relative_error = 0.0;
  constexpr double absolute_tolerance = 1e-3;
  constexpr double relative_tolerance = 2e-4;
  for (int row = 0; row < M; ++row) {
    for (int col = 0; col < N; ++col) {
      double expected = 0.0;
      for (int k = 0; k < K; ++k) {
        expected += static_cast<double>(h_A[row * K + k]) *
                    static_cast<double>(h_B[k * N + col]);
      }

      const double actual = h_C[row * N + col];
      const double absolute_error = std::fabs(actual - expected);
      const double scale = std::max(std::fabs(expected), 1.0);
      const double relative_error = absolute_error / scale;
      max_absolute_error = std::max(max_absolute_error, absolute_error);
      max_relative_error = std::max(max_relative_error, relative_error);

      if (absolute_error > absolute_tolerance + relative_tolerance * scale) {
        if (correct) {
          std::fprintf(stderr,
                       "First mismatch at C[%d, %d]: got %.9g, expected %.9g "
                       "(absolute error %.3e, relative error %.3e)\n",
                       row, col, actual, expected, absolute_error,
                       relative_error);
        }
        correct = false;
      }
    }
  }

  std::printf("GEMM verification: %s (max absolute error %.3e, max relative "
              "error %.3e)\n",
              correct ? "PASSED" : "FAILED", max_absolute_error,
              max_relative_error);

  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_B));
  CUDA_CHECK(cudaFree(d_C));
  return correct ? 0 : 1;
}
