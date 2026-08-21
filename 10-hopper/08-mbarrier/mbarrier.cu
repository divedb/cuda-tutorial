#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "helpers.h"

__device__ __forceinline__ uint32_t shared_address(const void* pointer) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(pointer));
}

__device__ __forceinline__ void mbarrier_init(uint64_t* barrier,
                                               uint32_t arrivals) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 : : "r"(shared_address(barrier)), "r"(arrivals));
#endif
}

__device__ __forceinline__ void mbarrier_arrive(uint64_t* barrier) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                 : : "r"(shared_address(barrier)) : "memory");
#endif
}

__device__ __forceinline__ void mbarrier_wait(uint64_t* barrier,
                                               uint32_t phase) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{ .reg .pred ready;\n"
        "MB_WAIT%=: mbarrier.try_wait.parity.shared::cta.b64 "
        "ready, [%0], %1;\n"
        "@!ready bra MB_WAIT%=;\n }"
        : : "r"(shared_address(barrier)), "r"(phase) : "memory");
#endif
}

// The same barrier coordinates two phases. All threads are participants, so
// each must arrive exactly once per phase.
__global__ void mbarrier_kernel(const float* input, float* output) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ float values[];
    float* results = values + blockDim.x;
    __shared__ alignas(8) uint64_t barrier;

    const int rank = threadIdx.x;
    const int index = blockIdx.x * blockDim.x + rank;
    if (rank == 0) mbarrier_init(&barrier, blockDim.x);
    __syncthreads(); // required only to publish the initialized barrier object

    // Phase 0: publish input, then consume the right neighbor's value.
    values[rank] = input[index];
    mbarrier_arrive(&barrier);
    mbarrier_wait(&barrier, 0);

    const int neighbor = (rank + 1) % blockDim.x;
    const float transformed = 2.0f * values[rank] + values[neighbor];

    // Phase 1: reuse the automatically re-armed barrier to publish results.
    results[rank] = transformed;
    mbarrier_arrive(&barrier);
    mbarrier_wait(&barrier, 1);

    // Reading the left neighbor proves that phase-1 shared stores are visible.
    const int left = (rank + blockDim.x - 1) % blockDim.x;
    output[index] = transformed + results[left];
#endif
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major < 9) {
        std::printf("SKIPPED: this mbarrier demo targets compute capability 9.0\n");
        return 0;
    }

    constexpr int block_size = 128;
    constexpr int blocks = 4;
    constexpr int count = block_size * blocks;
    std::vector<float> input(count), output(count);
    for (int i = 0; i < count; ++i) input[i] = float(i % 29);

    float *d_input = nullptr, *d_output = nullptr;
    CUDA_CHECK(cudaMalloc(&d_input, count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, count * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_input, input.data(), count * sizeof(float),
                          cudaMemcpyHostToDevice));

    mbarrier_kernel<<<blocks, block_size, 2 * block_size * sizeof(float)>>>(
        d_input, d_output);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(output.data(), d_output, count * sizeof(float),
                          cudaMemcpyDeviceToHost));

    bool passed = true;
    for (int block = 0; block < blocks; ++block) {
        for (int rank = 0; rank < block_size; ++rank) {
            const int index = block * block_size + rank;
            const int right = block * block_size + (rank + 1) % block_size;
            const int left = block * block_size +
                             (rank + block_size - 1) % block_size;
            const float self_value = 2.0f * input[index] + input[right];
            const int left_right = block * block_size + rank;
            const float left_value = 2.0f * input[left] + input[left_right];
            passed &= std::fabs(output[index] - (self_value + left_value)) < 1e-5f;
        }
    }
    std::printf("mbarrier (2 reusable phases): %s\n",
                passed ? "PASSED" : "FAILED");
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    return passed ? 0 : 1;
}
