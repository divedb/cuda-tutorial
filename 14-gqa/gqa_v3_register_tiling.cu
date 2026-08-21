#include "challenge_harness.h"

constexpr int BX = 16, BY = 16, TM = 4, BK = 16;

__global__ void gemm_v3(const float* A, const float* B, float* C, int M, int N,
                        int K) {
  __shared__ float As[BY * TM][BK];
  __shared__ float Bs[BK][BX];
  const int block_row = blockIdx.y * BY * TM;
  const int col = blockIdx.x * BX + threadIdx.x;
  float acc[TM] = {};

  for (int kt = 0; kt < K; kt += BK) {
#pragma unroll
    for (int i = 0; i < TM; ++i) {
      const int local_row = threadIdx.y + i * BY;
      const int row = block_row + local_row;
      As[local_row][threadIdx.x] = row < M && kt + threadIdx.x < K
                                       ? A[row * K + kt + threadIdx.x]
                                       : 0.0f;
    }

    Bs[threadIdx.y][threadIdx.x] = kt + threadIdx.y < K && col < N
                                       ? B[(kt + threadIdx.y) * N + col]
                                       : 0.0f;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < BK; ++k) {
#pragma unroll
      for (int i = 0; i < TM; ++i) {
        // PUZZLE: select the shared-memory row owned by accumulator i.
        const int local_row = threadIdx.y + i * BY;
        acc[i] = fmaf(As[local_row][k], Bs[k][threadIdx.x], acc[i]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    // PUZZLE: map each accumulator to a distinct output row.
    const int row = block_row + threadIdx.y + i * BY;
    if (row < M && col < N) C[row * N + col] = acc[i];
  }
}

void launch(const float* A, const float* B, float* C, int M, int N, int K) {
  gemm_v3<<<dim3((N + BX - 1) / BX, (M + BY * TM - 1) / (BY * TM)),
            dim3(BX, BY)>>>(A, B, C, M, N, K);
}
int main(int argc, char** argv) {
  return run_gemm_challenge(argc, argv, "v3 register tiling", launch);
}
