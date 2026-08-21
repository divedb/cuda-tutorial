#include <cuda.h>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "helpers.h"

constexpr int kRows = 32;
constexpr int kCols = 32;
constexpr int kTileRows = 8;
constexpr int kTileCols = 16;

__device__ __forceinline__ uint32_t shared_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__global__ void tma_copy_kernel(const __grid_constant__ CUtensorMap map,
                                float* output) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __shared__ alignas(128) float tile[kTileRows][kTileCols];
    __shared__ alignas(8) uint64_t barrier;

    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"
                     : : "r"(shared_addr(&barrier)));
        asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
    }
    __syncthreads();

    // Only one elected thread describes and launches the complete 2-D copy.
    // Coordinates are ordered fastest-changing dimension first: column, row.
    if (threadIdx.x == 0) {
        const int col = blockIdx.x * kTileCols;
        const int row = blockIdx.y * kTileRows;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                     : : "r"(shared_addr(&barrier)),
                         "r"(kTileRows * kTileCols * int(sizeof(float)))
                     : "memory");
        asm volatile(
            "cp.async.bulk.tensor.2d.shared::cluster.global.tile."
            "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
            :
            : "r"(shared_addr(tile)), "l"(&map), "r"(col), "r"(row),
              "r"(shared_addr(&barrier))
            : "memory");
    }

    if (threadIdx.x == 0) {
        asm volatile(
            "{ .reg .pred p;\n"
            "WAIT%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n"
            "@!p bra WAIT%=;\n }"
            : : "r"(shared_addr(&barrier)) : "memory");
    }
    __syncthreads();

    for (int i = threadIdx.x; i < kTileRows * kTileCols; i += blockDim.x) {
        const int local_row = i / kTileCols;
        const int local_col = i % kTileCols;
        const int row = blockIdx.y * kTileRows + local_row;
        const int col = blockIdx.x * kTileCols + local_col;
        output[row * kCols + col] = tile[local_row][local_col] + 1.0f;
    }
#endif
}

static void check_driver(CUresult status, const char* operation) {
    if (status == CUDA_SUCCESS) return;
    const char* message = nullptr;
    cuGetErrorString(status, &message);
    std::fprintf(stderr, "%s failed: %s\n", operation,
                 message ? message : "unknown driver error");
    std::exit(EXIT_FAILURE);
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major < 9) {
        std::printf("SKIPPED: TMA requires compute capability 9.0\n");
        return 0;
    }
    constexpr int count = kRows * kCols;
    std::vector<float> input(count), output(count);
    for (int i = 0; i < count; ++i) input[i] = float(i);
    float *d_input = nullptr, *d_output = nullptr;
    CUDA_CHECK(cudaMalloc(&d_input, count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, count * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_input, input.data(), count * sizeof(float),
                          cudaMemcpyHostToDevice));

    CUtensorMap map{};
    // TMA dimensions are specified from fastest to slowest varying.
    const cuuint64_t global_dim[2] = {kCols, kRows};
    const cuuint64_t global_stride[1] = {kCols * sizeof(float)};
    const cuuint32_t box_dim[2] = {kTileCols, kTileRows};
    const cuuint32_t element_stride[2] = {1, 1};
    check_driver(cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, d_input, global_dim,
        global_stride, box_dim, element_stride, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE), "cuTensorMapEncodeTiled");

    dim3 grid(kCols / kTileCols, kRows / kTileRows);
    tma_copy_kernel<<<grid, 128>>>(map, d_output);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(output.data(), d_output, count * sizeof(float),
                          cudaMemcpyDeviceToHost));
    bool passed = true;
    for (int i = 0; i < count; ++i) passed &= output[i] == input[i] + 1.0f;
    std::printf("TMA 2-D tiled copy: %s\n", passed ? "PASSED" : "FAILED");
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    return passed ? 0 : 1;
}
