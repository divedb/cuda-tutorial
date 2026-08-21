#include "challenge_harness.h"

constexpr int BM = 64, BN = 64, BK = 8, TM = 4, TN = 4;

__device__ void load_stage(float As[2][BM][BK], float Bs[2][BK][BN], int stage,
                           const float* A, const float* B, int M, int N, int K,
                           int kt) {
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  for (int e = tid; e < BM * BK; e += 256) {
    const int r = e / BK, k = e % BK;
    As[stage][r][k] = blockIdx.y * BM + r < M && kt + k < K
                          ? A[(blockIdx.y * BM + r) * K + kt + k]
                          : 0.0f;
  }
  for (int e = tid; e < BK * BN; e += 256) {
    const int k = e / BN, c = e % BN;
    Bs[stage][k][c] = kt + k < K && blockIdx.x * BN + c < N
                          ? B[(kt + k) * N + blockIdx.x * BN + c]
                          : 0.0f;
  }
}

__global__ void gemm_v6(const float* A, const float* B, float* C, int M, int N,
                        int K) {
  __shared__ float As[2][BM][BK], Bs[2][BK][BN];
  const int row0 = blockIdx.y * BM + threadIdx.y * TM;
  const int col0 = blockIdx.x * BN + threadIdx.x * TN;
  float acc[TM][TN] = {};
  load_stage(As, Bs, 0, A, B, M, N, K, 0);  // Pipeline prologue.
  __syncthreads();

  const int tiles = (K + BK - 1) / BK;
  for (int tile = 0; tile < tiles; ++tile) {
    const int read_stage = tile & 1;
    const int write_stage = read_stage ^ 1;
    if (tile + 1 < tiles)
      load_stage(As, Bs, write_stage, A, B, M, N, K, (tile + 1) * BK);
    // This barrier alone does not overlap scalar loads with math. First make
    // the ping-pong protocol correct; v7 introduces true asynchronous copies.
    __syncthreads();
    for (int k = 0; k < BK; ++k)
      for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j)
          acc[i][j] = fmaf(As[read_stage][threadIdx.y * TM + i][k],
                           Bs[read_stage][k][threadIdx.x * TN + j], acc[i][j]);
    __syncthreads();
  }
  for (int i = 0; i < TM; ++i)
    for (int j = 0; j < TN; ++j)
      if (row0 + i < M && col0 + j < N)
        C[(row0 + i) * N + col0 + j] = acc[i][j];
}
void launch(const float* A, const float* B, float* C, int M, int N, int K) {
  gemm_v6<<<dim3((N + BN - 1) / BN, (M + BM - 1) / BM), dim3(16, 16)>>>(
      A, B, C, M, N, K);
}
int main(int argc, char** argv) {
  return run_gemm_challenge(argc, argv, "v6 double buffer", launch);
}
