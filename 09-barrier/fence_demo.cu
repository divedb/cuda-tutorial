#include <cmath>
#include <cstdio>
#include <vector>

#include "helpers.h"

// Publish a flag after all earlier memory operations by this thread. The flag
// store itself is relaxed; the preceding release fence supplies the ordering.
__device__ __forceinline__ void publish(unsigned* shared_flag) {
    const unsigned address =
        static_cast<unsigned>(__cvta_generic_to_shared(shared_flag));
    asm volatile(
        "fence.acq_rel.cta;\n\t"
        "st.relaxed.cta.shared.u32 [%0], 1;"
        :
        : "r"(address)
        : "memory");
}

// An acquire load that observes 1 synchronizes with the producer's publication.
// It ensures the following payload read cannot move before the flag observation.
__device__ __forceinline__ unsigned load_flag_acquire(
    const unsigned* shared_flag) {
    unsigned value;
    const unsigned address =
        static_cast<unsigned>(__cvta_generic_to_shared(shared_flag));
    asm volatile("ld.acquire.cta.shared.u32 %0, [%1];"
                 : "=r"(value)
                 : "r"(address)
                 : "memory");
    return value;
}

// Warp 0 contains 32 independent producers; warp 1 contains their corresponding
// consumers. Producer lane n communicates only with consumer lane n.
__global__ void fence_demo(float* output) {
    __shared__ float payload[32];
    __shared__ unsigned ready[32];

    const unsigned lane = threadIdx.x % 32;

    // Initialize flags before splitting into producer and consumer roles. This
    // bootstrap barrier is unrelated to the fence-based publication below.
    if (threadIdx.x < 32) {
        ready[lane] = 0;
    }
    __syncthreads();

    if (threadIdx.x < 32) {
        payload[lane] = 1000.0f + static_cast<float>(lane);

        // Orders payload[lane] before ready[lane] = 1, but does not wait for or
        // wake the consumer by itself. The flag is the communication mechanism.
        publish(&ready[lane]);
    } else {
        // Each consumer can proceed as soon as its own producer publishes. There
        // is no requirement for all 64 threads to reach a common program point.
        while (load_flag_acquire(&ready[lane]) == 0) {
        }
        output[lane] = payload[lane] * 2.0f;
    }
}

int main() {
    constexpr int count = 32;
    float* d_output = nullptr;
    CUDA_CHECK(cudaMalloc(&d_output, count * sizeof(float)));

    fence_demo<<<1, 64>>>(d_output);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> output(count);
    CUDA_CHECK(cudaMemcpy(output.data(), d_output, count * sizeof(float),
                          cudaMemcpyDeviceToHost));

    bool passed = true;
    for (int lane = 0; lane < count; ++lane) {
        const float expected = 2.0f * static_cast<float>(1000 + lane);
        if (std::fabs(output[lane] - expected) > 1e-5f) {
            std::fprintf(stderr, "Lane %d: got %.1f, expected %.1f\n", lane,
                         output[lane], expected);
            passed = false;
        }
    }

    std::printf("release-fence/acquire-load demo: %s\n",
                passed ? "PASSED" : "FAILED");
    std::printf("consumed values: %.1f .. %.1f\n", output.front(),
                output.back());

    CUDA_CHECK(cudaFree(d_output));
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
