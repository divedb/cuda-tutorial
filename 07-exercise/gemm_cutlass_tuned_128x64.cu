#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

#include "cutlass/gemm/device/gemm.h"
#include "cutlass/layout/matrix.h"
#include "helpers.h"

using CutlassGemm = cutlass::gemm::device::Gemm<
    float, cutlass::layout::RowMajor, float, cutlass::layout::RowMajor, float,
    cutlass::layout::RowMajor, float, cutlass::arch::OpClassSimt,
    cutlass::arch::Sm80, cutlass::gemm::GemmShape<128, 64, 8>,
    cutlass::gemm::GemmShape<32, 64, 8>, cutlass::gemm::GemmShape<1, 1, 1>,
    cutlass::epilogue::thread::LinearCombination<float, 1, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2, 1, 1,
    false>;

static void usage() {
  std::cerr << "Usage: ./gemm_cutlass <M> <N> <K>\n";
}

static void init_matrix(std::vector<float>& matrix) {
  for (float& value : matrix) {
    value = static_cast<float>(std::rand()) / RAND_MAX;
  }
}

static bool verify(const std::vector<float>& A,
                   const std::vector<float>& B,
                   const std::vector<float>& C, int M, int N, int K) {
  for (int row = 0; row < M; ++row) {
    for (int col = 0; col < N; ++col) {
      float expected = 0.0f;
      for (int k = 0; k < K; ++k) {
        expected += A[row * K + k] * B[k * N + col];
      }

      const float actual = C[row * N + col];
      const float diff = std::abs(actual - expected);
      const float tolerance = 1e-4f + 1e-4f * std::abs(expected);
      if (diff > tolerance) {
        std::cerr << std::setprecision(10) << "Mismatch at (" << row << ", "
                  << col << "): " << actual << " != " << expected
                  << ", diff=" << diff << '\n';
        return false;
      }
    }
  }
  return true;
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

  std::vector<float> hA(static_cast<size_t>(M) * K);
  std::vector<float> hB(static_cast<size_t>(K) * N);
  std::vector<float> hC(static_cast<size_t>(M) * N);
  init_matrix(hA);
  init_matrix(hB);

  float *dA = nullptr, *dB = nullptr, *dC = nullptr;
  CUDA_CHECK(cudaMalloc(&dA, hA.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dB, hB.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dC, hC.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(dC, 0, hC.size() * sizeof(float)));

  typename CutlassGemm::Arguments arguments(
      {M, N, K}, {dA, K}, {dB, N}, {dC, N}, {dC, N}, {1.0f, 0.0f});

  CutlassGemm gemm;
  cutlass::Status status = gemm.can_implement(arguments);
  if (status == cutlass::Status::kSuccess) {
    status = gemm(arguments);
  }
  if (status != cutlass::Status::kSuccess) {
    std::cerr << "CUTLASS GEMM failed: " << cutlassGetStatusString(status)
              << '\n';
    return EXIT_FAILURE;
  }

  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(hC.data(), dC, hC.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));

  const bool correct = verify(hA, hB, hC, M, N, K);

  CUDA_CHECK(cudaFree(dA));
  CUDA_CHECK(cudaFree(dB));
  CUDA_CHECK(cudaFree(dC));

  if (!correct) {
    return EXIT_FAILURE;
  }
  std::cout << "CUTLASS tuned 128x64 GEMM completed successfully!\n";
  return EXIT_SUCCESS;
}
