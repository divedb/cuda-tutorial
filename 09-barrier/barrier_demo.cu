#include <cmath>
#include <cstdio>
#include <vector>

#include "helpers.h"

// barrier.cta has 16 CTA-local resources, numbered 0 through 15.  The barrier
// id may be an immediate (as below) or a u32 register whose value is in [0, 15].
__device__ __forceinline__ void barrier_sync_all() {
    // With no count, every thread in the CTA must execute this instruction.
    asm volatile("barrier.cta.sync 0;" ::: "memory");
}

__device__ __forceinline__ void barrier_arrive_64() {
    // arrive is non-blocking and requires a non-zero count.  64 is a multiple
    // of the warp size, as required for a counted CTA barrier.
    asm volatile("barrier.cta.arrive 1, 64;" ::: "memory");
}

__device__ __forceinline__ void barrier_sync_64() {
    asm volatile("barrier.cta.sync 1, 64;" ::: "memory");
}

__device__ __forceinline__ unsigned barrier_count_if(bool condition) {
    unsigned count;
    const unsigned value = condition ? 1u : 0u;
    // Every CTA thread arrives at barrier 2.  In addition to synchronizing,
    // barrier.red.popc returns the number of participating true predicates.
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.u32 p, %1, 0;\n\t"
        "barrier.cta.red.popc.u32 %0, 2, p;\n\t"
        "}"
        : "=r"(count)
        : "r"(value)
        : "memory");
    return count;
}

__global__ void barrier_demo(const float* input, float* output,
                             unsigned* predicate_counts) {
    __shared__ float values[128];
    const unsigned tid = threadIdx.x;
    const unsigned index = blockIdx.x * blockDim.x + tid;

    // Resource 0: publish one value per thread, then synchronize the whole CTA.
    values[tid] = input[index];
    barrier_sync_all();
    output[index] = values[(tid + 1) % blockDim.x];

    // Resource 1: only the first two warps participate.  Warp 0 publishes data
    // and arrives without waiting; warp 1 arrives and waits before consuming it.
    // The count is the total number of participating threads, not a byte count.
    if (tid < 32) {
        values[tid] = 1000.0f + static_cast<float>(tid);
        barrier_arrive_64();
        // This work is legal after arrive because it does not change the data
        // that warp 0 published before arriving.
        output[index] += 1.0f;
    } else if (tid < 64) {
        barrier_sync_64();
        output[index] += values[tid - 32];
    }

    // Resource 2: synchronize all threads and count those whose lane is even.
    const unsigned count = barrier_count_if((tid & 1u) == 0);
    predicate_counts[index] = count;
}

int main() {
    constexpr int block_size = 128;
    constexpr int num_blocks = 2;
    constexpr int count = block_size * num_blocks;

    std::vector<float> input(count);
    std::vector<float> output(count);
    std::vector<unsigned> predicate_counts(count);
    for (int i = 0; i < count; ++i) {
        input[i] = static_cast<float>(i);
    }

    float* d_input = nullptr;
    float* d_output = nullptr;
    unsigned* d_predicate_counts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_input, count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_predicate_counts, count * sizeof(unsigned)));
    CUDA_CHECK(cudaMemcpy(d_input, input.data(), count * sizeof(float),
                          cudaMemcpyHostToDevice));

    barrier_demo<<<num_blocks, block_size>>>(d_input, d_output,
                                             d_predicate_counts);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(output.data(), d_output, count * sizeof(float),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(predicate_counts.data(), d_predicate_counts,
                          count * sizeof(unsigned), cudaMemcpyDeviceToHost));

    bool passed = true;
    for (int block = 0; block < num_blocks; ++block) {
        for (int tid = 0; tid < block_size; ++tid) {
            const int index = block * block_size + tid;
            const int neighbor = block * block_size + (tid + 1) % block_size;
            float expected = input[neighbor];
            if (tid < 32) {
                expected += 1.0f;
            } else if (tid < 64) {
                expected += 1000.0f + static_cast<float>(tid - 32);
            }
            if (std::fabs(output[index] - expected) > 1e-5f ||
                predicate_counts[index] != block_size / 2) {
                std::fprintf(stderr,
                             "Mismatch at block %d thread %d: output %.1f "
                             "(expected %.1f), count %u (expected %d)\n",
                             block, tid, output[index], expected,
                             predicate_counts[index], block_size / 2);
                passed = false;
                break;
            }
        }
    }

    std::printf("barrier.cta demo: %s\n", passed ? "PASSED" : "FAILED");
    std::printf("predicate reduction result: %u of %d threads\n",
                predicate_counts[0], block_size);

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    CUDA_CHECK(cudaFree(d_predicate_counts));
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
