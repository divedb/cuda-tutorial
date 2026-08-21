#include "helpers.h"
#include "timing.h"

__global__ void atomic_add_low(float* d_out, int n) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n) {
        atomicAdd(&d_out[idx], 1.0f);
    }
}

__global__ void atomic_add_medium(float* d_out, int n) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n) {
        int bucket = threadIdx.x % 16;
        atomicAdd(&d_out[blockIdx.x * 16 + bucket], 1.0f);
    }
}

__global__ void atomic_add_high(float* d_out, int n) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n) {
        atomicAdd(&d_out[0], 1.0f);
    }
}

__global__ void atomic_add_shared(float* d_out, int n) {
    __shared__ float s_sum;
    if (threadIdx.x == 0) s_sum = 0.0f;
    __syncthreads();

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n) {
        atomicAdd(&s_sum, 1.0f);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        atomicAdd(d_out, s_sum);
    }
}

int main() {
    int N = 1 << 22;
    int block_size = 256;
    int grid_size = (N + block_size - 1) / block_size;

    printf("=== Atomic Operation Contention Analysis ===\n");
    printf("Threads = %d, Block size = %d, Grid size = %d\n\n", N, block_size, grid_size);

    float *d_low, *d_med, *d_high, *d_shared;
    size_t low_bytes = N * sizeof(float);
    size_t med_bytes = grid_size * 16 * sizeof(float);
    cudaMalloc(&d_low, low_bytes);
    cudaMemset(d_low, 0, low_bytes);
    cudaMalloc(&d_med, med_bytes);
    cudaMemset(d_med, 0, med_bytes);
    cudaMalloc(&d_high, sizeof(float));
    cudaMemset(d_high, 0, sizeof(float));
    cudaMalloc(&d_shared, sizeof(float));
    cudaMemset(d_shared, 0, sizeof(float));

    GpuTimer timer;

    timer.start();
    atomic_add_low<<<grid_size, block_size>>>(d_low, N);
    timer.stop();
    timer.sync();
    float t_low = timer.elapsed_millis();

    timer.start();
    atomic_add_medium<<<grid_size, block_size>>>(d_med, N);
    timer.stop();
    timer.sync();
    float t_med = timer.elapsed_millis();

    timer.start();
    atomic_add_high<<<grid_size, block_size>>>(d_high, N);
    timer.stop();
    timer.sync();
    float t_high = timer.elapsed_millis();

    timer.start();
    atomic_add_shared<<<grid_size, block_size>>>(d_shared, N);
    timer.stop();
    timer.sync();
    float t_shared = timer.elapsed_millis();

    printf("%25s | %11s | %s\n", "Kernel", "Time (ms)", "Relative Perf");
    printf("%25s-+-%11s-+-%s\n", "-------------------------", "-----------", "--------------");
    printf("%25s | %11.3f | %10.2fx\n", "atomic_add_low (1:1)", t_low, t_high / t_low);
    printf("%25s | %11.3f | %10.2fx\n", "atomic_add_medium (16:1)", t_med, t_high / t_med);
    printf("%25s | %11.3f | %10.2fx\n", "atomic_add_high (1:1)", t_high, 1.0f);
    printf("%25s | %11.3f | %10.2fx\n", "atomic_add_shared (SMEM)", t_shared, t_high / t_shared);

    printf("\n");
    printf("High-contention atomics destroy performance. Use shared memory to reduce contention, or privatize and reduce.\n");

    cudaFree(d_low);
    cudaFree(d_med);
    cudaFree(d_high);
    cudaFree(d_shared);

    return 0;
}
