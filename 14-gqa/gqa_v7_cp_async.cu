#include "challenge_harness.h"

#include <cstdint>

constexpr int TILE = 32;

__device__ __forceinline__ void cp_async_16(void* dst, const void* src,
                                            int valid_bytes) {
#if __CUDA_ARCH__ >= 800
  const unsigned dst_shared = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :
               : "r"(dst_shared), "l"(src), "r"(valid_bytes));
#else
  if (valid_bytes == 16) *reinterpret_cast<float4*>(dst) =
      *reinterpret_cast<const float4*>(src);
#endif
}
__device__ __forceinline__ void cp_async_4(void* dst, const void* src,
                                           int valid_bytes) {
#if __CUDA_ARCH__ >= 800
  const unsigned dst_shared = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :
               : "r"(dst_shared), "l"(src), "r"(valid_bytes));
#else
  *static_cast<float*>(dst) = valid_bytes == 4
                                  ? *static_cast<const float*>(src)
                                  : 0.0f;
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;");
#endif
}
__device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 0;");
#endif
}

__global__ void gemm_v7(const float* A, const float* B, float* C, int M, int N,
                        int K) {
  // An unpadded 32-float stride keeps every float4 destination aligned for
  // the vector-sized cp.async fast path. v8 explores padded shared storage.
  __shared__ float As[TILE][TILE], Bs[TILE][TILE];
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int row0 = blockIdx.y * TILE + threadIdx.y * 2;
  const int col0 = blockIdx.x * TILE + threadIdx.x * 2;
  float acc[2][2] = {};

  for (int kt = 0; kt < K; kt += TILE) {
    // Each of 256 threads owns one float4 vector in each 32x32 tile.
    const int vector = tid;
    const int r = (vector * 4) / TILE;
    const int c = (vector * 4) % TILE;
    const int ar = blockIdx.y * TILE + r;
    const int bc = blockIdx.x * TILE + c;
    const int a_count = ar < M ? max(0, min(4, K - (kt + c))) : 0;
    const int b_count = kt + r < K ? max(0, min(4, N - bc)) : 0;
    const int a_valid = a_count * 4;
    const int b_valid = b_count * 4;
    const float* ap = a_valid ? A + ar * K + kt + c : A;
    const float* bp = b_valid ? B + (kt + r) * N + bc : B;
    if (a_count == 4 && (reinterpret_cast<uintptr_t>(ap) & 0xf) == 0)
      cp_async_16(&As[r][c], ap, 16);
    else
#pragma unroll
      for (int x = 0; x < 4; ++x)
        cp_async_4(&As[r][c + x], x < a_count ? ap + x : A,
                   x < a_count ? 4 : 0);
    if (b_count == 4 && (reinterpret_cast<uintptr_t>(bp) & 0xf) == 0)
      cp_async_16(&Bs[r][c], bp, 16);
    else
#pragma unroll
      for (int x = 0; x < 4; ++x)
        cp_async_4(&Bs[r][c + x], x < b_count ? bp + x : B,
                   x < b_count ? 4 : 0);
    cp_async_commit();

    // wait_group makes this thread's copy visible; the block barrier ensures
    // every other thread has also completed its portion of the tile.
    cp_async_wait();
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
  gemm_v7<<<dim3((N + TILE - 1) / TILE, (M + TILE - 1) / TILE),
            dim3(16, 16)>>>(A, B, C, M, N, K);
}
int main(int argc, char** argv) {
  return run_gemm_challenge(argc, argv, "v7 cp.async", launch);
}
