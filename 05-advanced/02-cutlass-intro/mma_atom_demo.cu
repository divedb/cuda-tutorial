#include <cuda_runtime.h>

#include <cute/tensor.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    cudaError_t error = (call);                                              \
    if (error != cudaSuccess) {                                              \
      std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(error));  \
      std::exit(EXIT_FAILURE);                                               \
    }                                                                        \
  } while (0)

// One warp executes one Ampere mma.sync instruction through a CuTe MMA_Atom:
//   C(16x8) = A(16x16) * B(8x16)^T + C(16x8).
// CuTe GEMM represents B as (N,K), hence the logical transpose above.
__global__ void mma_atom_kernel(cute::half_t const* A,
                                cute::half_t const* B,
                                float* C)
{
  using namespace cute;

  Tensor gA = make_tensor(make_gmem_ptr(A),
                          make_layout(make_shape(_16{}, _16{}),
                                      make_stride(_16{}, _1{})));
  Tensor gB = make_tensor(make_gmem_ptr(B),
                          make_layout(make_shape(_8{}, _16{}),
                                      make_stride(_16{}, _1{})));
  Tensor gC = make_tensor(make_gmem_ptr(C),
                          make_layout(make_shape(_16{}, _8{}),
                                      make_stride(_8{}, _1{})));

  // The operation supplies the PTX instruction. MMA_Atom adds its 32-thread
  // value mappings; make_tiled_mma turns the atom into a partitionable object.
  using Atom = MMA_Atom<SM80_16x8x16_F32F16F16F32_TN>;
  TiledMMA tiled_mma = make_tiled_mma(Atom{});
  ThrMMA thread_mma = tiled_mma.get_slice(threadIdx.x);

  // Every lane receives only the values it owns according to the atom's TV
  // (thread,value) layouts. Together, the warp covers the full matrices.
  Tensor tAgA = thread_mma.partition_A(gA);
  Tensor tBgB = thread_mma.partition_B(gB);
  Tensor tCgC = thread_mma.partition_C(gC);

  Tensor rA = thread_mma.make_fragment_A(tAgA);
  Tensor rB = thread_mma.make_fragment_B(tBgB);
  Tensor rC = thread_mma.make_fragment_C(tCgC);
  copy(tAgA, rA);
  copy(tBgB, rB);
  clear(rC);

  gemm(tiled_mma, rA, rB, rC);
  copy(rC, tCgC);
}

int main()
{
  using cute::half_t;
  constexpr int M = 16, N = 8, K = 16;

  std::vector<half_t> hA(M * K);
  std::vector<half_t> hB(N * K);
  std::vector<float> hC(M * N, 0.0f);
  for (int m = 0; m < M; ++m) {
    for (int k = 0; k < K; ++k) hA[m * K + k] = half_t((m + k) % 5 - 2);
  }
  for (int n = 0; n < N; ++n) {
    for (int k = 0; k < K; ++k) hB[n * K + k] = half_t((2 * n + k) % 3 - 1);
  }

  half_t *dA = nullptr, *dB = nullptr;
  float* dC = nullptr;
  CUDA_CHECK(cudaMalloc(&dA, hA.size() * sizeof(half_t)));
  CUDA_CHECK(cudaMalloc(&dB, hB.size() * sizeof(half_t)));
  CUDA_CHECK(cudaMalloc(&dC, hC.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(half_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(half_t), cudaMemcpyHostToDevice));

  mma_atom_kernel<<<1, 32>>>(dA, dB, dC);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(hC.data(), dC, hC.size() * sizeof(float), cudaMemcpyDeviceToHost));

  bool passed = true;
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      float reference = 0.0f;
      for (int k = 0; k < K; ++k) {
        reference += float(hA[m * K + k]) * float(hB[n * K + k]);
      }
      passed &= std::fabs(hC[m * N + n] - reference) < 1.0e-3f;
    }
  }

  std::printf("MMA_Atom: SM80 16x8x16, fp16 inputs, fp32 accumulator\n");
  std::printf("C[0,0..7]: ");
  for (int n = 0; n < N; ++n) std::printf("%5.0f ", hC[n]);
  std::printf("\n%s\n", passed ? "PASS" : "FAIL");

  CUDA_CHECK(cudaFree(dA));
  CUDA_CHECK(cudaFree(dB));
  CUDA_CHECK(cudaFree(dC));
  return passed ? 0 : 1;
}
