#include <cstdio>
#include <vector>

#include "helpers.h"

// Count the participating threads for which condition is true.
__device__ __forceinline__ unsigned barrier_red_popc(bool condition) {
    unsigned result;
    const unsigned value = condition ? 1u : 0u;
    asm volatile(
        "{\n\t"
        ".reg .pred input;\n\t"
        "setp.ne.u32 input, %1, 0;\n\t"
        "barrier.cta.red.popc.u32 %0, 0, input;\n\t"
        "}"
        : "=r"(result)
        : "r"(value)
        : "memory");
    return result;
}

// Return true only when every participating thread supplies true.
__device__ __forceinline__ unsigned barrier_red_and(bool condition) {
    unsigned result;
    const unsigned value = condition ? 1u : 0u;
    asm volatile(
        "{\n\t"
        ".reg .pred input, reduced;\n\t"
        "setp.ne.u32 input, %1, 0;\n\t"
        "barrier.cta.red.and.pred reduced, 1, input;\n\t"
        "selp.u32 %0, 1, 0, reduced;\n\t"
        "}"
        : "=r"(result)
        : "r"(value)
        : "memory");
    return result;
}

// Return true when at least one participating thread supplies true.
__device__ __forceinline__ unsigned barrier_red_or(bool condition) {
    unsigned result;
    const unsigned value = condition ? 1u : 0u;
    asm volatile(
        "{\n\t"
        ".reg .pred input, reduced;\n\t"
        "setp.ne.u32 input, %1, 0;\n\t"
        "barrier.cta.red.or.pred reduced, 2, input;\n\t"
        "selp.u32 %0, 1, 0, reduced;\n\t"
        "}"
        : "=r"(result)
        : "r"(value)
        : "memory");
    return result;
}

__global__ void barrier_red_demo(unsigned* popc_results,
                                 unsigned* and_results,
                                 unsigned* or_results) {
    const unsigned tid = threadIdx.x;
    const unsigned index = blockIdx.x * blockDim.x + tid;

    // Resource 0: one quarter of the 128 threads have a true predicate.
    popc_results[index] = barrier_red_popc((tid % 4) == 0);

    // Resource 1: all threads supply true, so the collective AND is true.
    and_results[index] = barrier_red_and(tid < blockDim.x);

    // Resource 2: only the last thread supplies true, which is sufficient for OR.
    or_results[index] = barrier_red_or(tid == blockDim.x - 1);
}

int main() {
    constexpr int block_size = 128;
    constexpr int num_blocks = 2;
    constexpr int count = block_size * num_blocks;

    unsigned* d_popc = nullptr;
    unsigned* d_and = nullptr;
    unsigned* d_or = nullptr;
    CUDA_CHECK(cudaMalloc(&d_popc, count * sizeof(unsigned)));
    CUDA_CHECK(cudaMalloc(&d_and, count * sizeof(unsigned)));
    CUDA_CHECK(cudaMalloc(&d_or, count * sizeof(unsigned)));

    barrier_red_demo<<<num_blocks, block_size>>>(d_popc, d_and, d_or);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<unsigned> popc(count), all(count), any(count);
    CUDA_CHECK(cudaMemcpy(popc.data(), d_popc, count * sizeof(unsigned),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(all.data(), d_and, count * sizeof(unsigned),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(any.data(), d_or, count * sizeof(unsigned),
                          cudaMemcpyDeviceToHost));

    bool passed = true;
    for (int i = 0; i < count; ++i) {
        if (popc[i] != block_size / 4 || all[i] != 1 || any[i] != 1) {
            std::fprintf(stderr,
                         "Thread %d: popc=%u (expected %d), and=%u, or=%u\n",
                         i, popc[i], block_size / 4, all[i], any[i]);
            passed = false;
            break;
        }
    }

    std::printf("barrier.red demo: %s\n", passed ? "PASSED" : "FAILED");
    std::printf("results seen by every thread: popc=%u, and=%u, or=%u\n",
                popc[0], all[0], any[0]);

    CUDA_CHECK(cudaFree(d_popc));
    CUDA_CHECK(cudaFree(d_and));
    CUDA_CHECK(cudaFree(d_or));
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
