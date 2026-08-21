#include <cmath>
#include <cstdio>
#include <vector>

#include "helpers.h"

// Arrive at one of the CTA's 16 barrier resources without waiting. The id is
// passed in a register and must have a value in the range 0..15.
__device__ __forceinline__ void counted_arrive(unsigned barrier_id) {
    asm volatile("barrier.cta.arrive %0, 64;" : : "r"(barrier_id) : "memory");
}

// Arrive at the same counted barrier and wait for all 64 participants.
__device__ __forceinline__ void counted_wait(unsigned barrier_id) {
    asm volatile("barrier.cta.sync %0, 64;" : : "r"(barrier_id) : "memory");
}

// One CTA contains 16 independent groups. Each group consists of a producer
// warp and a consumer warp and owns the barrier whose id equals group_id.
__global__ void sixteen_barriers(float* results) {
    __shared__ float messages[16][32];

    const unsigned warp_id = threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;
    const unsigned group_id = warp_id / 2;  // 0..15
    const bool producer = (warp_id % 2) == 0;

    if (producer) {
        messages[group_id][lane] =
            1000.0f * static_cast<float>(group_id) + static_cast<float>(lane);

        // The producer warp publishes its message and arrives, but does not
        // wait. Only this warp and its paired consumer use this barrier id.
        counted_arrive(group_id);
    } else {
        // The consumer warp contributes the other 32 arrivals and waits until
        // the producer's writes are visible.
        counted_wait(group_id);
        results[group_id * 32 + lane] = messages[group_id][lane];
    }
}

int main() {
    constexpr int barrier_count = 16;
    constexpr int values_per_barrier = 32;
    constexpr int result_count = barrier_count * values_per_barrier;
    constexpr int threads = barrier_count * 2 * 32;  // 1024 threads

    float* d_results = nullptr;
    CUDA_CHECK(cudaMalloc(&d_results, result_count * sizeof(float)));

    sixteen_barriers<<<1, threads>>>(d_results);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> results(result_count);
    CUDA_CHECK(cudaMemcpy(results.data(), d_results,
                          result_count * sizeof(float),
                          cudaMemcpyDeviceToHost));

    bool passed = true;
    for (int barrier = 0; barrier < barrier_count; ++barrier) {
        for (int lane = 0; lane < values_per_barrier; ++lane) {
            const float expected = static_cast<float>(barrier * 1000 + lane);
            const float actual = results[barrier * values_per_barrier + lane];
            if (std::fabs(actual - expected) > 1e-5f) {
                std::fprintf(stderr,
                             "Barrier %d lane %d: got %.1f, expected %.1f\n",
                             barrier, lane, actual, expected);
                passed = false;
            }
        }
    }

    std::printf("16 distinct barrier resources: %s\n",
                passed ? "PASSED" : "FAILED");
    for (int barrier = 0; barrier < barrier_count; ++barrier) {
        std::printf("barrier %2d transferred %.1f .. %.1f\n", barrier,
                    results[barrier * values_per_barrier],
                    results[barrier * values_per_barrier + 31]);
    }

    CUDA_CHECK(cudaFree(d_results));
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
