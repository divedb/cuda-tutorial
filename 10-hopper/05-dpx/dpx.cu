#include <algorithm>
#include <cstdio>
#include <vector>

#include "helpers.h"

__device__ __forceinline__ int dpx_viaddmax(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return __viaddmax_s32(a, b, c);
#else
    return max(a + b, c);
#endif
}

__device__ __forceinline__ int dpx_vimin3(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return __vimin3_s32(a, b, c);
#else
    return min(a, min(b, c));
#endif
}

__global__ void dpx_kernel(const int* a, const int* b, const int* c,
                           int* addmax, int* min3, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        addmax[i] = dpx_viaddmax(a[i], b[i], c[i]);
        min3[i] = dpx_vimin3(a[i], b[i], c[i]);
    }
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major < 9) {
        std::printf("SKIPPED: DPX acceleration requires compute capability 9.0\n");
        return 0;
    }
    constexpr int count = 4096;
    std::vector<int> a(count), b(count), c(count), addmax(count), min3(count);
    for (int i = 0; i < count; ++i) {
        a[i] = i % 97 - 48; b[i] = i % 31 - 15; c[i] = i % 53 - 26;
    }
    int *da, *db, *dc, *daddmax, *dmin3;
    CUDA_CHECK(cudaMalloc(&da, count * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&db, count * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dc, count * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&daddmax, count * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dmin3, count * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(da, a.data(), count * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, b.data(), count * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dc, c.data(), count * sizeof(int), cudaMemcpyHostToDevice));
    dpx_kernel<<<(count + 255) / 256, 256>>>(da, db, dc, daddmax, dmin3, count);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(addmax.data(), daddmax, count * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(min3.data(), dmin3, count * sizeof(int), cudaMemcpyDeviceToHost));
    bool passed = true;
    for (int i = 0; i < count; ++i) {
        passed &= addmax[i] == std::max(a[i] + b[i], c[i]);
        passed &= min3[i] == std::min(a[i], std::min(b[i], c[i]));
    }
    std::printf("DPX viaddmax + vimin3: %s\n", passed ? "PASSED" : "FAILED");
    CUDA_CHECK(cudaFree(da)); CUDA_CHECK(cudaFree(db)); CUDA_CHECK(cudaFree(dc));
    CUDA_CHECK(cudaFree(daddmax)); CUDA_CHECK(cudaFree(dmin3));
    return passed ? 0 : 1;
}
