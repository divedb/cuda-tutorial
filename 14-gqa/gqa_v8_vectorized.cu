#include "challenge_harness.h"

#include <cstdint>

constexpr int TILE = 32;

__global__ void gemm_v8(const float* A, const float* B, float* C, int M, int N,
                        int K) {
  // Four-float padding changes the bank mapping while preserving 16-byte row
  // alignment, so every in-bounds row can use vectorized shared stores.
  __shared__ float As[TILE][TILE + 4], Bs[TILE][TILE + 4];
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int row0 = blockIdx.y * TILE + threadIdx.y * 2;
  const int col0 = blockIdx.x * TILE + threadIdx.x * 2;
  float acc[2][2] = {};

  for (int kt = 0; kt < K; kt += TILE) {
    const int vector = tid;
    const int r = vector / (TILE / 4);
    const int c = (vector % (TILE / 4)) * 4;
    const int ar = blockIdx.y * TILE + r;
    const int bc = blockIdx.x * TILE + c;

    float* as_dst = &As[r][c];
    float* bs_dst = &Bs[r][c];
    const float* as_src = ar < M ? A + static_cast<size_t>(ar) * K + kt + c : A;
    const float* bs_src = kt + r < K
                              ? B + static_cast<size_t>(kt + r) * N + bc
                              : B;
    const bool a_full = ar < M && kt + c + 4 <= K;
    const bool b_full = kt + r < K && bc + 4 <= N;
    const bool a_aligned =
        ((reinterpret_cast<uintptr_t>(as_src) |
          reinterpret_cast<uintptr_t>(as_dst)) & 0xf) == 0;
    const bool b_aligned =
        ((reinterpret_cast<uintptr_t>(bs_src) |
          reinterpret_cast<uintptr_t>(bs_dst)) & 0xf) == 0;

    if (a_full && a_aligned)
      *reinterpret_cast<float4*>(as_dst) =
          *reinterpret_cast<const float4*>(as_src);
    else
#pragma unroll
      for (int x = 0; x < 4; ++x)
        as_dst[x] = ar < M && kt + c + x < K ? as_src[x] : 0.0f;

    if (b_full && b_aligned)
      *reinterpret_cast<float4*>(bs_dst) =
          *reinterpret_cast<const float4*>(bs_src);
    else
#pragma unroll
      for (int x = 0; x < 4; ++x)
        bs_dst[x] = kt + r < K && bc + x < N ? bs_src[x] : 0.0f;
    __syncthreads();
    for (int k = 0; k < TILE; ++k)
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
          acc[i][j] = fmaf(As[threadIdx.y * 2 + i][k],
                           Bs[k][threadIdx.x * 2 + j], acc[i][j]);
    __syncthreads();
  }
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j)
      if (row0 + i < M && col0 + j < N)
        C[(row0 + i) * N + col0 + j] = acc[i][j];
}
void launch(const float* A, const float* B, float* C, int M, int N, int K) {
  gemm_v8<<<dim3((N + TILE - 1) / TILE, (M + TILE - 1) / TILE),
            dim3(16, 16)>>>(A, B, C, M, N, K);
}
int main(int argc, char** argv) {
  return run_gemm_challenge(argc, argv, "v8 vectorized and padded", launch);
}
