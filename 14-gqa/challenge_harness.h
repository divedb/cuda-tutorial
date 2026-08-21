#ifndef GQA_CHALLENGE_HARNESS_H
#define GQA_CHALLENGE_HARNESS_H

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "helpers.h"

using GemmLaunch = void (*)(const float*, const float*, float*, int, int, int);

inline int run_gemm_challenge(int argc, char** argv, const char* version,
                              GemmLaunch launch) {
  if (argc != 4) {
    std::fprintf(stderr, "Usage: %s M N K\n", argv[0]);
    return EXIT_FAILURE;
  }
  const int M = std::atoi(argv[1]);
  const int N = std::atoi(argv[2]);
  const int K = std::atoi(argv[3]);
  if (M <= 0 || N <= 0 || K <= 0) {
    std::fprintf(stderr, "M, N, and K must be positive.\n");
    return EXIT_FAILURE;
  }

  const size_t as = static_cast<size_t>(M) * K;
  const size_t bs = static_cast<size_t>(K) * N;
  const size_t cs = static_cast<size_t>(M) * N;
  std::vector<float> A(as), B(bs), C(cs);
  for (size_t i = 0; i < as; ++i)
    A[i] = static_cast<float>(static_cast<int>(i % 31) - 15) / 16.0f;
  for (size_t i = 0; i < bs; ++i)
    B[i] = static_cast<float>(static_cast<int>((i * 7) % 29) - 14) / 15.0f;

  float *dA = nullptr, *dB = nullptr, *dC = nullptr;
  CUDA_CHECK(cudaMalloc(&dA, as * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dB, bs * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dC, cs * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(dA, A.data(), as * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, B.data(), bs * sizeof(float),
                        cudaMemcpyHostToDevice));

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  CUDA_CHECK(cudaEventRecord(start));
  launch(dA, dB, dC, M, N, K);
  CUDA_CHECK_LAST();
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  float milliseconds = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
  CUDA_CHECK(cudaMemcpy(C.data(), dC, cs * sizeof(float),
                        cudaMemcpyDeviceToHost));

  bool correct = true;
  double max_relative_error = 0.0;
  for (int row = 0; row < M; ++row) {
    for (int col = 0; col < N; ++col) {
      double expected = 0.0;
      for (int k = 0; k < K; ++k)
        expected += static_cast<double>(A[row * K + k]) * B[k * N + col];
      const double actual = C[row * N + col];
      const double error = std::fabs(actual - expected);
      const double scale = std::max(1.0, std::fabs(expected));
      max_relative_error = std::max(max_relative_error, error / scale);
      if (error > 1e-4 + 2e-4 * scale) {
        if (correct)
          std::fprintf(stderr,
                       "First mismatch C[%d,%d]: got %.9g, expected %.9g\n",
                       row, col, actual, expected);
        correct = false;
      }
    }
  }

  const double gflops = 2.0 * M * N * K / (milliseconds * 1.0e6);
  std::printf("%s: %s, %.3f ms, %.2f GFLOP/s, max relative error %.3e\n",
              version, correct ? "PASSED" : "FAILED", milliseconds, gflops,
              max_relative_error);

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(dA));
  CUDA_CHECK(cudaFree(dB));
  CUDA_CHECK(cudaFree(dC));
  return correct ? EXIT_SUCCESS : EXIT_FAILURE;
}

#endif
