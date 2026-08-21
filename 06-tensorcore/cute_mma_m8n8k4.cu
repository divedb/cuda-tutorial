#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <cute/atom/mma_atom.hpp>
#include <cute/atom/mma_traits_sm70.hpp>
#include <cute/tensor.hpp>

#include "helpers.h"

using ElementA = cute::half_t;
using ElementB = cute::half_t;
using MmaOperation = cute::SM70_8x8x4_F32F16F16F32_TN;
using MmaAtom = cute::MMA_Atom<MmaOperation>;

// TN corresponds to:
//   mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32
//
// One warp executes four independent 8x8x4 operations:
//   operation 0: lanes  0-3  and 16-19
//   operation 1: lanes  4-7  and 20-23
//   operation 2: lanes  8-11 and 24-27
//   operation 3: lanes 12-15 and 28-31

__device__ __forceinline__
void load_c_fragment(float const* C, int lane, int operation, float (&c)[8])
{
#pragma unroll
  for (int i = 0; i < 8; ++i)
  {
    int const row = (lane & 1) + (i & 2) + (lane >= 16 ? 4 : 0);
    int const col = (lane & 2) + (i & 1) + (i & 4);
    c[i] = C[operation * 64 + row * 8 + col];
  }
}

__device__ __forceinline__
void store_d_fragment(float* D, int lane, int operation, float const (&d)[8])
{
#pragma unroll
  for (int i = 0; i < 8; ++i)
  {
    int const row = (lane & 1) + (i & 2) + (lane >= 16 ? 4 : 0);
    int const col = (lane & 2) + (i & 1) + (i & 4);
    D[operation * 64 + row * 8 + col] = d[i];
  }
}

__global__ void cute_mma_m8n8k4_kernel(ElementA const* A,
                                       ElementB const* B,
                                       float const* C,
                                       float* D)
{
  int const lane = threadIdx.x & 31;
  int const operation = (lane & 15) >> 2;
  int const lane_in_quad = lane & 3;
  int const matrix_half_offset = lane >= 16 ? 4 : 0;

  // A is row-major. This lane owns A[row, 0..3].
  int const a_offset =
      operation * 32 + (lane_in_quad + matrix_half_offset) * 4;
  ElementA a[4] = {
      A[a_offset + 0], A[a_offset + 1],
      A[a_offset + 2], A[a_offset + 3]};

  // B is column-major. This lane owns B[0..3, col].
  int const b_offset =
      operation * 32 + (lane_in_quad + matrix_half_offset) * 4;
  ElementB b[4] = {
      B[b_offset + 0], B[b_offset + 1],
      B[b_offset + 2], B[b_offset + 3]};

  float c[8];
  float d[8];
  load_c_fragment(C, lane, operation, c);

  // Register-backed rank-1 tensors expected by MMA_Atom::call().
  auto fragment_A = cute::make_tensor(
      cute::make_rmem_ptr(a), cute::make_layout(cute::_4{}));
  auto fragment_B = cute::make_tensor(
      cute::make_rmem_ptr(b), cute::make_layout(cute::_4{}));
  auto fragment_C = cute::make_tensor(
      cute::make_rmem_ptr(c), cute::make_layout(cute::_8{}));
  auto fragment_D = cute::make_tensor(
      cute::make_rmem_ptr(d), cute::make_layout(cute::_8{}));

  MmaAtom mma;
  mma.call(fragment_D, fragment_A, fragment_B, fragment_C);

  store_d_fragment(D, lane, operation, d);
}

int main()
{
  constexpr int Operations = 4;
  constexpr int AElements = Operations * 8 * 4;
  constexpr int BElements = Operations * 4 * 8;
  constexpr int CDElements = Operations * 8 * 8;

  ElementA logical_A[AElements];
  ElementB logical_B[BElements];
  ElementA stored_A[AElements];
  ElementB stored_B[BElements];
  float C[CDElements];
  float reference[CDElements];
  float result[CDElements] = {};

  for (int op = 0; op < Operations; ++op)
  {
    for (int row = 0; row < 8; ++row)
    {
      for (int k = 0; k < 4; ++k)
      {
        int const logical_index = op * 32 + row * 4 + k;
        logical_A[logical_index] =
            ElementA(0.25f * float(1 + op + row + k));

        // A is stored row-major.
        stored_A[op * 32 + row * 4 + k] = logical_A[logical_index];
      }
    }

    for (int k = 0; k < 4; ++k)
    {
      for (int col = 0; col < 8; ++col)
      {
        int const logical_index = op * 32 + k * 8 + col;
        logical_B[logical_index] =
            ElementB(0.125f * float(2 + 2 * op + col - k));

        // B is logically 4x8 and stored column-major.
        stored_B[op * 32 + col * 4 + k] = logical_B[logical_index];
      }
    }

    for (int row = 0; row < 8; ++row)
    {
      for (int col = 0; col < 8; ++col)
      {
        int const index = op * 64 + row * 8 + col;
        C[index] = 0.5f * float(op) + 0.01f * float(row - col);
        reference[index] = C[index];

        for (int k = 0; k < 4; ++k)
        {
          reference[index] +=
              float(logical_A[op * 32 + row * 4 + k]) *
              float(logical_B[op * 32 + k * 8 + col]);
        }
      }
    }
  }

  ElementA* device_A = nullptr;
  ElementB* device_B = nullptr;
  float* device_C = nullptr;
  float* device_D = nullptr;
  CUDA_CHECK(cudaMalloc(&device_A, sizeof(stored_A)));
  CUDA_CHECK(cudaMalloc(&device_B, sizeof(stored_B)));
  CUDA_CHECK(cudaMalloc(&device_C, sizeof(C)));
  CUDA_CHECK(cudaMalloc(&device_D, sizeof(result)));
  CUDA_CHECK(cudaMemcpy(device_A, stored_A, sizeof(stored_A),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(device_B, stored_B, sizeof(stored_B),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(device_C, C, sizeof(C), cudaMemcpyHostToDevice));

  cute_mma_m8n8k4_kernel<<<1, 32>>>(
      device_A, device_B, device_C, device_D);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(result, device_D, sizeof(result),
                        cudaMemcpyDeviceToHost));

  bool passed = true;
  float max_error = 0.0f;
  for (int i = 0; i < CDElements; ++i)
  {
    float const error = std::fabs(result[i] - reference[i]);
    max_error = std::fmax(max_error, error);
    passed &= error <= 1.0e-3f;
  }

  std::printf("CuTe SM70_8x8x4_F32F16F16F32_TN: %s "
              "(max error %.6g)\n",
              passed ? "PASS" : "FAIL", max_error);

  CUDA_CHECK(cudaFree(device_A));
  CUDA_CHECK(cudaFree(device_B));
  CUDA_CHECK(cudaFree(device_C));
  CUDA_CHECK(cudaFree(device_D));
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
