#include <cstdio>
#include <vector>

#include "helpers.h"

constexpr int kWarpGroupThreads = 128;
constexpr int kThreads = 3 * kWarpGroupThreads;
constexpr int kTileElements = kWarpGroupThreads;
constexpr int kStages = 16;

__device__ __forceinline__ void warpgroup_barrier(int id) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // Each ID is used by exactly one 128-thread warp group.
    if (id == 1) asm volatile("bar.sync 1, 128;" : : : "memory");
    if (id == 2) asm volatile("bar.sync 2, 128;" : : : "memory");
    if (id == 3) asm volatile("bar.sync 3, 128;" : : : "memory");
#endif
}

__device__ __forceinline__ void wait_for_state(int* state, int expected) {
    while (atomicAdd(state, 0) != expected) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(64);
#endif
    }
}

// Warp group 0 is the producer. Warp groups 1 and 2 are consumers and own
// alternating shared-memory slots. In a GEMM, the producer copies with TMA and
// consumers compute with WGMMA; scalar operations keep this demo focused on
// the scheduling and ownership protocol.
__global__ void ping_pong_kernel(const float* input, float* output) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __shared__ float slots[2][kTileElements];
    __shared__ int state[2]; // 0 = empty/producer-owned, 1 = full/consumer-owned

    const int warpgroup = threadIdx.x / kWarpGroupThreads;
    const int rank = threadIdx.x % kWarpGroupThreads;
    if (threadIdx.x < 2) state[threadIdx.x] = 0;
    __syncthreads();

    if (warpgroup == 0) {
        for (int stage = 0; stage < kStages; ++stage) {
            const int slot = stage & 1;
            wait_for_state(&state[slot], 0);
            slots[slot][rank] = input[stage * kTileElements + rank];
            warpgroup_barrier(1);
            if (rank == 0) {
                __threadfence_block();
                atomicExch(&state[slot], 1);
            }
        }
    } else {
        const int slot = warpgroup - 1;
        const int barrier_id = warpgroup + 1;
        for (int stage = slot; stage < kStages; stage += 2) {
            wait_for_state(&state[slot], 1);
            const float value = slots[slot][rank];
            output[stage * kTileElements + rank] = 2.0f * value + stage;
            warpgroup_barrier(barrier_id);
            if (rank == 0) {
                __threadfence_block();
                atomicExch(&state[slot], 0);
            }
        }
    }
#endif
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major < 9) {
        std::printf("SKIPPED: this ping-pong demo targets Hopper warp groups\n");
        return 0;
    }

    constexpr int count = kStages * kTileElements;
    std::vector<float> input(count), output(count);
    for (int i = 0; i < count; ++i) input[i] = float(i % 113) * 0.25f;

    float *d_input = nullptr, *d_output = nullptr;
    CUDA_CHECK(cudaMalloc(&d_input, count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, count * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_input, input.data(), count * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_output, 0, count * sizeof(float)));

    ping_pong_kernel<<<1, kThreads>>>(d_input, d_output);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(output.data(), d_output, count * sizeof(float),
                          cudaMemcpyDeviceToHost));

    bool passed = true;
    for (int stage = 0; stage < kStages; ++stage) {
        for (int i = 0; i < kTileElements; ++i) {
            const int index = stage * kTileElements + i;
            passed &= output[index] == 2.0f * input[index] + stage;
        }
    }
    std::printf("ping-pong pipeline (%d stages, 2 consumers): %s\n", kStages,
                passed ? "PASSED" : "FAILED");
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    return passed ? 0 : 1;
}
