#include "challenge_harness.h"

constexpr int BM = 64, BN = 64, BK = 8, TM = 4, TN = 4;

__global__ void gemm_v5(const float* A, const float* B, float* C, int M, int N,
                        int K) {
  __shared__ float As[BM][BK], Bs[BK][BN];
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  // A block contains a 2x4 arrangement of 32x16 warp tiles.
  constexpr int WARPS_N = BN / 16;
  const int warp_row = warp / WARPS_N;
  const int warp_col = warp % WARPS_N;
  const int lane_row = lane / 4;
  const int lane_col = lane % 4;
  const int micro_row = warp_row * 32 + lane_row * TM;
  const int micro_col = warp_col * 16 + lane_col * TN;
  float acc[TM][TN] = {};

  for (int kt = 0; kt < K; kt += BK) {
    for (int e = tid; e < BM * BK; e += 256) {
      const int r = e / BK, k = e % BK;
      As[r][k] = blockIdx.y * BM + r < M && kt + k < K
                     ? A[(blockIdx.y * BM + r) * K + kt + k]
                     : 0.0f;
    }
    for (int e = tid; e < BK * BN; e += 256) {
      const int k = e / BN, c = e % BN;
      Bs[k][c] = kt + k < K && blockIdx.x * BN + c < N
                     ? B[(kt + k) * N + blockIdx.x * BN + c]
                     : 0.0f;
    }
    __syncthreads();
    for (int k = 0; k < BK; ++k)
      for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j)
          acc[i][j] =
              fmaf(As[micro_row + i][k], Bs[k][micro_col + j], acc[i][j]);
    __syncthreads();
  }
  for (int i = 0; i < TM; ++i)
    for (int j = 0; j < TN; ++j) {
      const int row = blockIdx.y * BM + micro_row + i;
      const int col = blockIdx.x * BN + micro_col + j;
      if (row < M && col < N) C[row * N + col] = acc[i][j];
    }
}
void launch(const float* A, const float* B, float* C, int M, int N, int K) {
  gemm_v5<<<dim3((N + BN - 1) / BN, (M + BM - 1) / BM), 256>>>(A, B, C, M,
                                                               N, K);
}
int main(int argc, char** argv) {
  return run_gemm_challenge(argc, argv, "v5 warp tiling", launch);
}
