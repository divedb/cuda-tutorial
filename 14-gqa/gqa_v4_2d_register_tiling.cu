#include "challenge_harness.h"

constexpr int BM = 64, BN = 64, BK = 8, TM = 4, TN = 4;

__global__ void gemm_v4(const float* A, const float* B, float* C, int M, int N,
                        int K) {
  __shared__ float As[BM][BK], Bs[BK][BN];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int tid = ty * blockDim.x + tx;
  float acc[TM][TN] = {};

  for (int kt = 0; kt < K; kt += BK) {
    for (int e = tid; e < BM * BK; e += blockDim.x * blockDim.y) {
      const int r = e / BK, k = e % BK;
      As[r][k] = blockIdx.y * BM + r < M && kt + k < K
                     ? A[(blockIdx.y * BM + r) * K + kt + k]
                     : 0.0f;
    }
    for (int e = tid; e < BK * BN; e += blockDim.x * blockDim.y) {
      const int k = e / BN, c = e % BN;
      Bs[k][c] = kt + k < K && blockIdx.x * BN + c < N
                     ? B[(kt + k) * N + blockIdx.x * BN + c]
                     : 0.0f;
    }
    __syncthreads();
    for (int k = 0; k < BK; ++k) {
      float ar[TM], br[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i)
        ar[i] = As[ty * TM + i][k];
#pragma unroll
      for (int j = 0; j < TN; ++j)
        br[j] = Bs[k][tx * TN + j];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
          acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
    }
    __syncthreads();
  }
  for (int i = 0; i < TM; ++i)
    for (int j = 0; j < TN; ++j) {
      const int row = blockIdx.y * BM + ty * TM + i;
      const int col = blockIdx.x * BN + tx * TN + j;
      if (row < M && col < N) C[row * N + col] = acc[i][j];
    }
}

void launch(const float* A, const float* B, float* C, int M, int N, int K) {
  gemm_v4<<<dim3((N + BN - 1) / BN, (M + BM - 1) / BM), dim3(16, 16)>>>(
      A, B, C, M, N, K);
}
int main(int argc, char** argv) {
  return run_gemm_challenge(argc, argv, "v4 2-D register tiling", launch);
}
