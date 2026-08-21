#include "helpers.h"

#include <algorithm>
#include <cstdio>
#include <vector>

// PTX cache operators are performance hints.  These wrappers make the exact
// instruction visible in generated PTX instead of relying on compiler policy.
__device__ __forceinline__ float load_ca(const float* p) {
    float value;
    asm volatile("ld.global.ca.f32 %0, [%1];" : "=f"(value) : "l"(p));
    return value;
}

__device__ __forceinline__ float load_cg(const float* p) {
    float value;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(value) : "l"(p));
    return value;
}

__device__ __forceinline__ float load_cs(const float* p) {
    float value;
    asm volatile("ld.global.cs.f32 %0, [%1];" : "=f"(value) : "l"(p));
    return value;
}

template <int CacheOperator>
__global__ void reuse_kernel(const float* __restrict__ input,
                             float* __restrict__ output, int elements,
                             int repeats) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int threads = gridDim.x * blockDim.x;
    float sum = 0.0f;

    // The grid repeatedly revisits the same small working set.  .ca may reuse
    // L1, .cg deliberately bypasses L1, and .cs requests evict-first treatment.
    for (int repeat = 0; repeat < repeats; ++repeat) {
        for (int i = tid; i < elements; i += threads) {
            if constexpr (CacheOperator == 0) {
                sum += load_ca(input + i);
            } else if constexpr (CacheOperator == 1) {
                sum += load_cg(input + i);
            } else {
                sum += load_cs(input + i);
            }
        }
    }
    output[tid] = sum;
}

template <int CacheOperator>
float benchmark(const float* input, float* output, int elements, int repeats,
                int blocks, int threads, int iterations) {
    // Warm up JIT compilation and caches.
    reuse_kernel<CacheOperator><<<blocks, threads>>>(input, output, elements,
                                                     repeats);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t begin, end;
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&end));
    CUDA_CHECK(cudaEventRecord(begin));
    for (int i = 0; i < iterations; ++i) {
        reuse_kernel<CacheOperator><<<blocks, threads>>>(
            input, output, elements, repeats);
    }
    CUDA_CHECK(cudaEventRecord(end));
    CUDA_CHECK(cudaEventSynchronize(end));

    float milliseconds = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, begin, end));
    CUDA_CHECK(cudaEventDestroy(begin));
    CUDA_CHECK(cudaEventDestroy(end));
    return milliseconds / iterations;
}

int main(int argc, char** argv) {
    int device = 0;
    CUDA_CHECK(cudaSetDevice(device));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    print_device_info(device);

    // The default 128 KiB working set is intentionally small enough for L1 on
    // many GPUs.  Pass another KiB value to explore the L1/L2 boundary.
    const int kib = argc > 1 ? std::max(1, std::atoi(argv[1])) : 128;
    const int elements = kib * 1024 / static_cast<int>(sizeof(float));
    const int repeats = argc > 2 ? std::max(1, std::atoi(argv[2])) : 1000;
    const int iterations = 10;
    const int threads = 256;
    const int blocks = std::max(1, prop.multiProcessorCount);
    const int output_elements = blocks * threads;

    std::vector<float> host(elements, 1.0f);
    float *input = nullptr, *output = nullptr;
    CUDA_CHECK(cudaMalloc(&input, elements * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&output, output_elements * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(input, host.data(), elements * sizeof(float),
                          cudaMemcpyHostToDevice));

    const float ca_ms =
        benchmark<0>(input, output, elements, repeats, blocks, threads,
                     iterations);
    const float cg_ms =
        benchmark<1>(input, output, elements, repeats, blocks, threads,
                     iterations);
    const float cs_ms =
        benchmark<2>(input, output, elements, repeats, blocks, threads,
                     iterations);

    printf("\nWorking set: %d KiB, repeats: %d, blocks: %d\n", kib, repeats,
           blocks);
    printf("%-8s %-12s %-42s\n", "PTX", "time (ms)", "requested behavior");
    printf("%-8s %-12.3f %s\n", "ld.ca", ca_ms,
           "cache in L1 and L2 (default load policy)");
    printf("%-8s %-12.3f %s\n", "ld.cg", cg_ms,
           "bypass L1; cache in L2");
    printf("%-8s %-12.3f %s\n", "ld.cs", cs_ms,
           "streaming/evict-first in L1 and L2");
    printf("\nThese are performance hints, so timing order is GPU-dependent.\n");
    printf("Try 32, 128, and 4096 KiB, then inspect cache metrics with ncu.\n");

    // Consume one result to provide a simple correctness check.
    float result = 0.0f;
    CUDA_CHECK(cudaMemcpy(&result, output, sizeof(float),
                          cudaMemcpyDeviceToHost));
    if (result <= 0.0f) {
        fprintf(stderr, "Unexpected result: %f\n", result);
        return EXIT_FAILURE;
    }

    CUDA_CHECK(cudaFree(input));
    CUDA_CHECK(cudaFree(output));
    return EXIT_SUCCESS;
}
