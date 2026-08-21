#include <cstdio>

#include "helpers.h"

__device__ __constant__ int uniform_iterations;

// blockIdx.x and the loop trip count are identical for every lane in a warp.
// On architectures with a uniform datapath, ptxas can keep this state in the
// scalar uniform register file instead of duplicating it in every lane.
__global__ __noinline__ void uniform_register_predicate(const float* input,
                                                         float* output,
                                                         unsigned long long* tags,
                                                         unsigned long long seed) {
    // This 64-bit per-CTA pointer calculation is uniform. Its low-word add
    // produces a carry in UP0, consumed by the high-word add.
    const size_t block_offset = size_t(blockIdx.x) * blockDim.x;
    input += block_offset;
    output += block_offset;

    // A uniform 64-bit add uses a uniform predicate for the carry bit.
    const unsigned long long tag = seed + blockIdx.x;
    if (threadIdx.x == 0) tags[blockIdx.x] = tag;

    float value = input[threadIdx.x];
#pragma unroll 1
    for (int iteration = 0; iteration < uniform_iterations; ++iteration)
        value = value * 1.0001f + float(blockIdx.x);

    output[threadIdx.x] = value;
}

int main() {
    constexpr int count = 1024;
    constexpr int threads = 128;
    constexpr int iterations = 8;
    float *input = nullptr, *output = nullptr;
    unsigned long long* tags = nullptr;

    CUDA_CHECK(cudaMalloc(&input, count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&output, count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&tags, (count / threads) * sizeof(*tags)));
    CUDA_CHECK(cudaMemset(input, 0, count * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(uniform_iterations, &iterations,
                                  sizeof(iterations)));
    uniform_register_predicate<<<count / threads, threads>>>(
        input, output, tags, 0xfffffffffffffffcull);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::puts("uniform register/predicate kernel: PASSED");
    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
    CUDA_CHECK(cudaFree(tags));
    return 0;
}
