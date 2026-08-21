#include <cuda_fp8.h>
#include <cmath>
#include <cstdio>
#include <vector>

#include "helpers.h"

__global__ void fp8_roundtrip(const float* input, float* e4m3, float* e5m2,
                              int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        __nv_fp8_e4m3 a = __nv_fp8_e4m3(input[i]);
        __nv_fp8_e5m2 b = __nv_fp8_e5m2(input[i]);
        e4m3[i] = float(a);
        e5m2[i] = float(b);
    }
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major < 9) {
        std::printf("SKIPPED: this FP8 Hopper demo requires compute capability 9.0\n");
        return 0;
    }
    const std::vector<float> input = {-100.f, -10.f, -1.f, -0.1f, 0.f,
                                      0.1f, 1.f, 10.f, 100.f, 400.f};
    const int count = int(input.size());
    std::vector<float> e4m3(count), e5m2(count);
    float *di, *d4, *d5;
    CUDA_CHECK(cudaMalloc(&di, count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d4, count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d5, count * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(di, input.data(), count * sizeof(float), cudaMemcpyHostToDevice));
    fp8_roundtrip<<<1, 32>>>(di, d4, d5, count);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(e4m3.data(), d4, count * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(e5m2.data(), d5, count * sizeof(float), cudaMemcpyDeviceToHost));
    bool passed = true;
    for (int i = 0; i < count; ++i) {
        passed &= std::isfinite(e4m3[i]) && std::isfinite(e5m2[i]);
        std::printf("%8.3f -> E4M3 %8.3f, E5M2 %8.3f\n",
                    input[i], e4m3[i], e5m2[i]);
    }
    std::printf("sizeof(E4M3)=%zu, sizeof(E5M2)=%zu: %s\n",
                sizeof(__nv_fp8_e4m3), sizeof(__nv_fp8_e5m2),
                passed && sizeof(__nv_fp8_e4m3) == 1 ? "PASSED" : "FAILED");
    CUDA_CHECK(cudaFree(di)); CUDA_CHECK(cudaFree(d4)); CUDA_CHECK(cudaFree(d5));
    return passed ? 0 : 1;
}
