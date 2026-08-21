#include "challenge_harness.h"

constexpr int TILE = 16;

__global__ void gemm_v2(const float* A, const float* B, float* C, int M, int N,
                        int K) {
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE];
  const int row = blockIdx.y * TILE + threadIdx.y;
  const int col = blockIdx.x * TILE + threadIdx.x;
  float sum = 0.0f;

  for (int tile = 0; tile < (K + TILE - 1) / TILE; ++tile) {
    // PUZZLE: which coordinate varies with threadIdx.x for a coalesced A load?
    const int a_col = tile * TILE + threadIdx.x;
    // PUZZLE: which coordinate varies with threadIdx.y for a B tile row?
    const int b_row = tile * TILE + threadIdx.y;
    As[threadIdx.y][threadIdx.x] =
        row < M && a_col < K ? A[row * K + a_col] : 0.0f;
    Bs[threadIdx.y][threadIdx.x] =
        b_row < K && col < N ? B[b_row * N + col] : 0.0f;

    // Why must every thread reach both barriers, including boundary threads?
    __syncthreads();
#pragma unroll
    for (int k = 0; k < TILE; ++k)
      sum = fmaf(As[threadIdx.y][k], Bs[k][threadIdx.x], sum);
    __syncthreads();
  }
  if (row < M && col < N) C[row * N + col] = sum;
}

void launch(const float* A, const float* B, float* C, int M, int N, int K) {
  gemm_v2<<<dim3((N + TILE - 1) / TILE, (M + TILE - 1) / TILE),
            dim3(TILE, TILE)>>>(A, B, C, M, N, K);
}
int main(int argc, char** argv) {
  return run_gemm_challenge(argc, argv, "v2 shared tiling", launch);
}
