#include <cmath>
#include <cstdio>
#include <vector>

#include "helpers.h"

// One producer warp plus one consumer warp means 64 participants in each
// counted barrier phase.
__device__ __forceinline__ void signal_data_ready() {
    asm volatile("barrier.cta.arrive 0, 64;" ::: "memory");
}

__device__ __forceinline__ void wait_for_data_ready() {
    asm volatile("barrier.cta.sync 0, 64;" ::: "memory");
}

__device__ __forceinline__ void signal_buffer_free() {
    asm volatile("barrier.cta.arrive 1, 64;" ::: "memory");
}

__device__ __forceinline__ void wait_for_buffer_free() {
    asm volatile("barrier.cta.sync 1, 64;" ::: "memory");
}

__global__ void producer_consumer(float* output, int iterations) {
    __shared__ float buffer[32];

    const unsigned lane = threadIdx.x % 32;
    const bool producer = threadIdx.x < 32;

    if (producer) {
        for (int iteration = 0; iteration < iterations; ++iteration) {
            // Barrier 1 from the previous iteration completed before this point,
            // so no consumer can still be reading the buffer.
            buffer[lane] = 1000.0f * static_cast<float>(iteration) + lane;

            // Publish the buffer and continue without waiting on barrier 0.
            signal_data_ready();

            // This stands for useful work that does not touch the shared buffer.
            float independent = static_cast<float>(iteration + lane);
            independent = independent * independent + 1.0f;
            if (independent < 0.0f) {  // prevents optimizing the example away
                output[lane] = independent;
            }

            // The producer contributes its 32 arrivals to barrier 1 and waits.
            // The barrier completes only after the consumer finishes reading and
            // contributes the other 32 arrivals with signal_buffer_free().
            wait_for_buffer_free();
        }
    } else {
        for (int iteration = 0; iteration < iterations; ++iteration) {
            // Arrive at barrier 0 and wait for the producer's 32 arrivals.
            wait_for_data_ready();

            // Consumption must finish before signaling that the buffer is free.
            output[iteration * 32 + lane] = buffer[lane] * 2.0f;

            // Acknowledge consumption without waiting. The producer is waiting
            // at barrier 1 and may overwrite the buffer only after this arrival.
            signal_buffer_free();
        }
    }
}

int main() {
    constexpr int iterations = 8;
    constexpr int lanes = 32;
    constexpr int output_count = iterations * lanes;

    float* d_output = nullptr;
    CUDA_CHECK(cudaMalloc(&d_output, output_count * sizeof(float)));

    // Exactly two warps: warp 0 produces and warp 1 consumes.
    producer_consumer<<<1, 64>>>(d_output, iterations);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> output(output_count);
    CUDA_CHECK(cudaMemcpy(output.data(), d_output,
                          output_count * sizeof(float),
                          cudaMemcpyDeviceToHost));

    bool passed = true;
    for (int iteration = 0; iteration < iterations; ++iteration) {
        for (int lane = 0; lane < lanes; ++lane) {
            const float expected = 2.0f * static_cast<float>(iteration * 1000 + lane);
            const float actual = output[iteration * lanes + lane];
            if (std::fabs(actual - expected) > 1e-5f) {
                std::fprintf(stderr,
                             "Iteration %d lane %d: got %.1f, expected %.1f\n",
                             iteration, lane, actual, expected);
                passed = false;
            }
        }
    }

    std::printf("two-barrier producer/consumer: %s\n",
                passed ? "PASSED" : "FAILED");
    std::printf("last iteration consumed: %.1f .. %.1f\n",
                output[(iterations - 1) * lanes], output[output_count - 1]);

    CUDA_CHECK(cudaFree(d_output));
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
