#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "helpers.h"
#include "timing.h"

constexpr int BM = 16;
constexpr int BK = 16;
constexpr int BN = 16;
constexpr int TM = 4;

__global__ void gemm_1d_register_kernel(const float* A, const float* B,
                                        float* C, int M, int N, int K) {
  __shared__ float sA[BM][BK];
  __shared__ float sB[BK][BN];

  const int block_row = blockIdx.y * BM;
  const int block_col = blockIdx.x * BN;
  float acc[TM] = {0.0f};

  for (int k = 0; k < K; k += BK) {
    for (int j = 0; j < TM; ++j) {
      int tile_row = j * blockDim.y + threadIdx.y;
      int global_row = block_row + tile_row;
      int global_col = k + threadIdx.x;

      if (global_row < M && global_col < K) {
        sA[tile_row][threadIdx.x] = A[global_row * K + global_col];
      } else {
        sA[tile_row][threadIdx.x] = 0.0f;
      }
    }

    for (int j = 0; j < TM; ++j) {
      int tile_row = j * blockDim.y + threadIdx.y;
      int global_row = k + tile_row;
      int global_col = block_col + threadIdx.x;

      sB[tile_row][threadIdx.x] = (global_row < K && global_col < N)
                                      ? B[global_row * N + global_col]
                                      : 0.0f;
    }

    __syncthreads();

    for (int i = 0; i < BK; ++i) {
      for (int j = 0; j < TM; ++j) {
        int tile_row = j * blockDim.y + threadIdx.y;
        acc[j] += sA[tile_row][i] * sB[i][threadIdx.x];
      }
    }

    __syncthreads();
  }

  for (int j = 0; j < TM; ++j) {
    int tile_row = j * blockDim.y + threadIdx.y;
    int global_row = block_row + tile_row;
    int global_col = block_col + threadIdx.x;

    if (global_row < M && global_col < N) {
      C[global_row * N + global_col] = acc[j];
    }
  }
}

void gemm_cpu_reference(const float* A, const float* B, float* C, int M, int N,
                        int K) {
  for (int i = 0; i < M; ++i) {
    for (int j = 0; j < N; ++j) {
      float sum = 0.0f;
      for (int k = 0; k < K; ++k) {
        sum += A[i * K + k] * B[k * N + j];
      }
      C[i * N + j] = sum;
    }
  }
}

int main(int argc, char** argv) {
  int M = 1024;
  int N = 1024;
  int K = 1024;
  if (argc == 4) {
    M = std::atoi(argv[1]);
    N = std::atoi(argv[2]);
    K = std::atoi(argv[3]);
  }

  const size_t bytes_a = static_cast<size_t>(M) * K * sizeof(float);
  const size_t bytes_b = static_cast<size_t>(K) * N * sizeof(float);
  const size_t bytes_c = static_cast<size_t>(M) * N * sizeof(float);

  std::vector<float> h_A(static_cast<size_t>(M) * K);
  std::vector<float> h_B(static_cast<size_t>(K) * N);
  std::vector<float> h_C(static_cast<size_t>(M) * N, 0.0f);
  std::vector<float> h_C_ref(static_cast<size_t>(M) * N, 0.0f);

  std::srand(0);
  for (size_t i = 0; i < h_A.size(); ++i)
    h_A[i] = static_cast<float>(std::rand()) / RAND_MAX;
  for (size_t i = 0; i < h_B.size(); ++i)
    h_B[i] = static_cast<float>(std::rand()) / RAND_MAX;

  float* d_A = nullptr;
  float* d_B = nullptr;
  float* d_C = nullptr;
  CUDA_CHECK(cudaMalloc(&d_A, bytes_a));
  CUDA_CHECK(cudaMalloc(&d_B, bytes_b));
  CUDA_CHECK(cudaMalloc(&d_C, bytes_c));

  CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes_a, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes_b, cudaMemcpyHostToDevice));

  dim3 blockDim(BN, BM / TM);
  dim3 gridDim((N + BN - 1) / BN, (M + BM - 1) / BM);

  printf("[1D Register-Tiled GEMM] M=%d N=%d K=%d\n", M, N, K);
  printf("Grid=(%d,%d), Block=(%d,%d)\n", gridDim.x, gridDim.y, blockDim.x,
         blockDim.y);

  gemm_1d_register_kernel<<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK_LAST();

  constexpr int kIters = 20;
  GpuTimer timer;
  timer.start();
  for (int i = 0; i < kIters; ++i) {
    gemm_1d_register_kernel<<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K);
  }
  timer.stop();
  timer.sync();
  CUDA_CHECK_LAST();

  const float total_ms = timer.elapsed_millis();
  const float avg_ms = total_ms / kIters;
  const double flops = 2.0 * static_cast<double>(M) * N * K;
  const double tflops = flops / (avg_ms * 1e-3) / 1e12;

  CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes_c, cudaMemcpyDeviceToHost));

  gemm_cpu_reference(h_A.data(), h_B.data(), h_C_ref.data(), M, N, K);

  const float atol = 1e-3f;
  const float rtol = 1e-3f;
  float max_abs_err = 0.0f;
  int mismatch_count = 0;
  const size_t elements_c = static_cast<size_t>(M) * N;

  for (size_t i = 0; i < elements_c; ++i) {
    float abs_err = fabsf(h_C[i] - h_C_ref[i]);
    float tol = atol + rtol * fabsf(h_C_ref[i]);
    if (abs_err > tol) {
      ++mismatch_count;
    }
    max_abs_err = std::max(max_abs_err, abs_err);
  }

  printf("Average time over %d iterations: %.3f ms\n", kIters, avg_ms);
  printf("Throughput: %.3f TFLOP/s\n", tflops);

  if (mismatch_count == 0) {
    printf("Verification PASSED (max abs error = %.6f)\n", max_abs_err);
  } else {
    printf("Verification FAILED: mismatches = %d / %zu, max abs error = %.6f\n",
           mismatch_count, elements_c, max_abs_err);
  }

  cudaFree(d_A);
  cudaFree(d_B);
  cudaFree(d_C);

  return mismatch_count == 0 ? 0 : 1;
}