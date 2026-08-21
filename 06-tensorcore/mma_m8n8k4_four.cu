#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                   \
  do                                                                       \
  {                                                                        \
    cudaError_t error = (call);                                            \
    if (error != cudaSuccess)                                              \
    {                                                                      \
      std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(error)); \
      std::exit(EXIT_FAILURE);                                             \
    }                                                                      \
  } while (0)

// One warp executes four independent 8x8x4 MMAs:
//   operation 0: lanes 0-3 and 16-19
//   operation 1: lanes 4-7 and 20-23
//   operation 2: lanes 8-11 and 24-27
//   operation 3: lanes 12-15 and 28-31

__device__ __forceinline__ uint32_t pack_half2(half low, half high)
{
  return uint32_t(__half_as_ushort(low)) |
         (uint32_t(__half_as_ushort(high)) << 16);
}

__device__ __forceinline__
void load_c_fragment(float const *C, int lane, int operation, float (&c)[8])
{
#pragma unroll
  for (int i = 0; i < 8; ++i)
  {
    int const row = (lane & 1) + (i & 2) + (lane >= 16 ? 4 : 0);
    int const col = (i & 4) + (lane & 2) + (i & 1);
    c[i] = C[operation * 64 + row * 8 + col];
  }
}

__device__ __forceinline__
void store_d_fragment(float *D, int lane, int operation, float const (&d)[8])
{
#pragma unroll
  for (int i = 0; i < 8; ++i)
  {
    int const row = (lane & 1) + (i & 2) + (lane >= 16 ? 4 : 0);
    int const col = (i & 4) + (lane & 2) + (i & 1);
    D[operation * 64 + row * 8 + col] = d[i];
  }
}

// A: row-major 8x4
// B: column-major 4x8
__global__ void mma_m8n8k4_row_col(half const *A,
                                   half const *B,
                                   float const *C,
                                   float *D)
{
  int const lane = threadIdx.x & 31;
  int const operation = (lane & 15) >> 2;
  int const lane4 = lane & 3;
  int const high4 = lane >= 16 ? 4 : 0;

  // .row A fragment: A[lane4 + high4, 0..3].
  int const a_offset = operation * 32 + (lane4 + high4) * 4;
  uint32_t const a01 = pack_half2(A[a_offset], A[a_offset + 1]);
  uint32_t const a23 = pack_half2(A[a_offset + 2], A[a_offset + 3]);

  // .col B fragment: B[0..3, lane4 + high4].
  int const b_offset = operation * 32 + (lane4 + high4) * 4;
  uint32_t const b01 = pack_half2(B[b_offset], B[b_offset + 1]);
  uint32_t const b23 = pack_half2(B[b_offset + 2], B[b_offset + 3]);

  float c[8];
  load_c_fragment(C, lane, operation, c);
  float d[8];

  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, "
      "{%8, %9}, {%10, %11}, "
      "{%12, %13, %14, %15, %16, %17, %18, %19};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]),
        "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "r"(a01), "r"(a23), "r"(b01), "r"(b23),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
        "f"(c[4]), "f"(c[5]), "f"(c[6]), "f"(c[7]));

  store_d_fragment(D, lane, operation, d);
}

// A: row-major 8x4
// B: row-major 4x8
__global__ void mma_m8n8k4_row_row(half const *A,
                                   half const *B,
                                   float const *C,
                                   float *D)
{
  int const lane = threadIdx.x & 31;
  int const operation = (lane & 15) >> 2;
  int const lane4 = lane & 3;
  int const high4 = lane >= 16 ? 4 : 0;

  // .row A fragment: A[lane4 + high4, 0..3].
  int const a_offset = operation * 32 + (lane4 + high4) * 4;
  uint32_t const a01 = pack_half2(A[a_offset], A[a_offset + 1]);
  uint32_t const a23 = pack_half2(A[a_offset + 2], A[a_offset + 3]);

  // .row B fragment: B[lane4, high4 + 0..3].
  int const b_offset = operation * 32 + lane4 * 8 + high4;
  uint32_t const b01 = pack_half2(B[b_offset], B[b_offset + 1]);
  uint32_t const b23 = pack_half2(B[b_offset + 2], B[b_offset + 3]);

  float c[8];
  load_c_fragment(C, lane, operation, c);
  float d[8];

  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, "
      "{%8, %9}, {%10, %11}, "
      "{%12, %13, %14, %15, %16, %17, %18, %19};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]),
        "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "r"(a01), "r"(a23), "r"(b01), "r"(b23),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
        "f"(c[4]), "f"(c[5]), "f"(c[6]), "f"(c[7]));

  store_d_fragment(D, lane, operation, d);
}

// A: column-major 8x4
// B: column-major 4x8
__global__ void mma_m8n8k4_col_col(half const *A,
                                   half const *B,
                                   float const *C,
                                   float *D)
{
  int const lane = threadIdx.x & 31;
  int const operation = (lane & 15) >> 2;
  int const lane4 = lane & 3;
  int const high4 = lane >= 16 ? 4 : 0;

  // .col A fragment: A[high4 + 0..3, lane4].
  int const a_offset = operation * 32 + lane4 * 8 + high4;
  uint32_t const a01 = pack_half2(A[a_offset], A[a_offset + 1]);
  uint32_t const a23 = pack_half2(A[a_offset + 2], A[a_offset + 3]);

  // .col B fragment: B[0..3, lane4 + high4].
  int const b_offset = operation * 32 + (lane4 + high4) * 4;
  uint32_t const b01 = pack_half2(B[b_offset], B[b_offset + 1]);
  uint32_t const b23 = pack_half2(B[b_offset + 2], B[b_offset + 3]);

  float c[8];
  load_c_fragment(C, lane, operation, c);
  float d[8];

  asm volatile(
      "mma.sync.aligned.m8n8k4.col.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, "
      "{%8, %9}, {%10, %11}, "
      "{%12, %13, %14, %15, %16, %17, %18, %19};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]),
        "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "r"(a01), "r"(a23), "r"(b01), "r"(b23),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
        "f"(c[4]), "f"(c[5]), "f"(c[6]), "f"(c[7]));

  store_d_fragment(D, lane, operation, d);
}

// A: column-major 8x4
// B: row-major 4x8
__global__ void mma_m8n8k4_col_row(half const *A,
                                   half const *B,
                                   float const *C,
                                   float *D)
{
  int const lane = threadIdx.x & 31;
  int const operation = (lane & 15) >> 2;
  int const lane4 = lane & 3;
  int const high4 = lane >= 16 ? 4 : 0;

  // .col A fragment: A[high4 + 0..3, lane4].
  int const a_offset = operation * 32 + lane4 * 8 + high4;
  uint32_t const a01 = pack_half2(A[a_offset], A[a_offset + 1]);
  uint32_t const a23 = pack_half2(A[a_offset + 2], A[a_offset + 3]);

  // .row B fragment: B[lane4, high4 + 0..3].
  int const b_offset = operation * 32 + lane4 * 8 + high4;
  uint32_t const b01 = pack_half2(B[b_offset], B[b_offset + 1]);
  uint32_t const b23 = pack_half2(B[b_offset + 2], B[b_offset + 3]);

  float c[8];
  load_c_fragment(C, lane, operation, c);
  float d[8];

  asm volatile(
      "mma.sync.aligned.m8n8k4.col.row.f32.f16.f16.f32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, "
      "{%8, %9}, {%10, %11}, "
      "{%12, %13, %14, %15, %16, %17, %18, %19};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]),
        "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "r"(a01), "r"(a23), "r"(b01), "r"(b23),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
        "f"(c[4]), "f"(c[5]), "f"(c[6]), "f"(c[7]));

  store_d_fragment(D, lane, operation, d);
}

int matrix_index(bool column_major,
                 int operation,
                 int row,
                 int col,
                 int rows,
                 int cols)
{
  int const base = operation * rows * cols;
  return column_major ? base + row + col * rows
                      : base + row * cols + col;
}

bool run_case(char const *name,
              bool a_is_col,
              bool b_is_col,
              half const *logical_A,
              half const *logical_B,
              float const *C,
              float const *reference)
{
  constexpr int Operations = 4;
  constexpr int AElements = Operations * 8 * 4;
  constexpr int BElements = Operations * 4 * 8;
  constexpr int CDElements = Operations * 8 * 8;

  half stored_A[AElements];
  half stored_B[BElements];
  float result[CDElements] = {};

  for (int op = 0; op < Operations; ++op)
  {
    for (int row = 0; row < 8; ++row)
      for (int col = 0; col < 4; ++col)
        stored_A[matrix_index(a_is_col, op, row, col, 8, 4)] =
            logical_A[op * 32 + row * 4 + col];

    for (int row = 0; row < 4; ++row)
      for (int col = 0; col < 8; ++col)
        stored_B[matrix_index(b_is_col, op, row, col, 4, 8)] =
            logical_B[op * 32 + row * 8 + col];
  }

  half *device_A = nullptr;
  half *device_B = nullptr;
  float *device_C = nullptr;
  float *device_D = nullptr;
  CUDA_CHECK(cudaMalloc(&device_A, sizeof(stored_A)));
  CUDA_CHECK(cudaMalloc(&device_B, sizeof(stored_B)));
  CUDA_CHECK(cudaMalloc(&device_C, CDElements * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&device_D, CDElements * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(device_A, stored_A, sizeof(stored_A),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(device_B, stored_B, sizeof(stored_B),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(device_C, C, CDElements * sizeof(float),
                        cudaMemcpyHostToDevice));

  if (a_is_col)
  {
    if (b_is_col)
      mma_m8n8k4_col_col<<<1, 32>>>(device_A, device_B, device_C, device_D);
    else
      mma_m8n8k4_col_row<<<1, 32>>>(device_A, device_B, device_C, device_D);
  }
  else if (b_is_col)
    mma_m8n8k4_row_col<<<1, 32>>>(device_A, device_B, device_C, device_D);
  else
    mma_m8n8k4_row_row<<<1, 32>>>(device_A, device_B, device_C, device_D);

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

  std::printf("%-7s: %s (max error %.6g)\n",
              name, passed ? "PASS" : "FAIL", max_error);

  CUDA_CHECK(cudaFree(device_A));
  CUDA_CHECK(cudaFree(device_B));
  CUDA_CHECK(cudaFree(device_C));
  CUDA_CHECK(cudaFree(device_D));
  return passed;
}

int main()
{
  constexpr int Operations = 4;
  constexpr int AElements = Operations * 8 * 4;
  constexpr int BElements = Operations * 4 * 8;
  constexpr int CDElements = Operations * 8 * 8;

  half logical_A[AElements];
  half logical_B[BElements];
  float C[CDElements];
  float reference[CDElements];

  for (int op = 0; op < Operations; ++op)
  {
    for (int row = 0; row < 8; ++row)
      for (int k = 0; k < 4; ++k)
        logical_A[op * 32 + row * 4 + k] =
            __float2half(0.25f * float(1 + op + row + k));

    for (int k = 0; k < 4; ++k)
      for (int col = 0; col < 8; ++col)
        logical_B[op * 32 + k * 8 + col] =
            __float2half(0.125f * float(2 + 2 * op + col - k));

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
              __half2float(logical_A[op * 32 + row * 4 + k]) *
              __half2float(logical_B[op * 32 + k * 8 + col]);
        }
      }
    }
  }

  bool const row_row_passed =
      run_case("row.row", false, false, logical_A, logical_B, C, reference);
  bool const row_col_passed =
      run_case("row.col", false, true, logical_A, logical_B, C, reference);
  bool const col_row_passed =
      run_case("col.row", true, false, logical_A, logical_B, C, reference);
  bool const col_col_passed =
      run_case("col.col", true, true, logical_A, logical_B, C, reference);

  return row_row_passed && row_col_passed &&
                 col_row_passed && col_col_passed
             ? EXIT_SUCCESS
             : EXIT_FAILURE;
}
