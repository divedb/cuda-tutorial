#include "helpers.h"
#include "timing.h"
#include <stdlib.h>
#include <math.h>

const int N = 1 << 20;
const int BLOCK_SIZE = 256;

__global__ void fast_kernel(volatile float* data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        data[idx] = data[idx] * 1.01f + 0.01f;
    }
}

__global__ void medium_kernel(volatile float* data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = data[idx];
        for (int i = 0; i < 30; i++) {
            v = sinf(v * 1.1f + 0.5f) * cosf(v * 0.9f + 0.3f);
        }
        data[idx] = v;
    }
}

__global__ void heavy_kernel(volatile float* data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = data[idx];
        for (int i = 0; i < 500; i++) {
            v = sinf(cosf(v * 0.5f + 0.1f) * sinf(v * 0.7f + 0.2f));
            v = cosf(sinf(v * 0.3f + 0.4f) * cosf(v * 0.6f + 0.8f));
        }
        data[idx] = v;
    }
}

int main() {
    printf("Profiling demo: compare sequential vs stream execution\n");
    printf("======================================================\n\n");

    int dev_id = 0;
    CUDA_CHECK(cudaSetDevice(dev_id));
    print_device_info(dev_id);

    dim3 block(BLOCK_SIZE);
    dim3 grid(get_grid_size(N, BLOCK_SIZE));

    float *d_data;
    CUDA_CHECK(cudaMalloc(&d_data, N * sizeof(float)));

    float* h_init = (float*)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) {
        h_init[i] = (float)(i % 100) / 100.0f;
    }
    CUDA_CHECK(cudaMemcpy(d_data, h_init, N * sizeof(float), cudaMemcpyHostToDevice));

    printf("--- Sequential Execution ---\n");
    GpuTimer seq_timer;
    seq_timer.start();
    fast_kernel<<<grid, block>>>(d_data, N);
    CUDA_CHECK_LAST();
    medium_kernel<<<grid, block>>>(d_data, N);
    CUDA_CHECK_LAST();
    heavy_kernel<<<grid, block>>>(d_data, N);
    CUDA_CHECK_LAST();
    seq_timer.stop();
    seq_timer.sync();
    float seq_ms = seq_timer.elapsed_millis();
    printf("  Total sequential time: %.3f ms\n\n", seq_ms);

    printf("--- Streamed Execution (2 streams) ---\n");
    cudaStream_t s1, s2;
    CUDA_CHECK(cudaStreamCreate(&s1));
    CUDA_CHECK(cudaStreamCreate(&s2));

    CUDA_CHECK(cudaMemcpy(d_data, h_init, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t stream_start, stream_stop;
    CUDA_CHECK(cudaEventCreate(&stream_start));
    CUDA_CHECK(cudaEventCreate(&stream_stop));

    CUDA_CHECK(cudaEventRecord(stream_start, 0));
    fast_kernel<<<grid, block, 0, s1>>>(d_data, N);
    medium_kernel<<<grid, block, 0, s2>>>(d_data, N);
    heavy_kernel<<<grid, block, 0, s1>>>(d_data, N);

    fast_kernel<<<grid, block, 0, s2>>>(d_data, N);
    medium_kernel<<<grid, block, 0, s1>>>(d_data, N);
    heavy_kernel<<<grid, block, 0, s2>>>(d_data, N);

    CUDA_CHECK(cudaEventRecord(stream_stop, 0));
    CUDA_CHECK(cudaEventSynchronize(stream_stop));

    float stream_ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&stream_ms, stream_start, stream_stop));
    printf("  Total streamed time: %.3f ms\n", stream_ms);

    float speedup = seq_ms / stream_ms;
    printf("  Speedup: %.2fx\n\n", speedup);

    printf("--- Timing Breakdown ---\n");
    printf("  Sequential:  %.3f ms\n", seq_ms);
    printf("  Streamed:    %.3f ms\n", stream_ms);
    printf("  Speedup:     %.2fx\n", speedup);
    printf("  Note: Speedup limited by kernel imbalance and hardware resources.\n");
    printf("  Use Nsight Systems (nsys profile) to visualize stream overlap.\n");

    CUDA_CHECK(cudaEventDestroy(stream_start));
    CUDA_CHECK(cudaEventDestroy(stream_stop));
    CUDA_CHECK(cudaStreamDestroy(s1));
    CUDA_CHECK(cudaStreamDestroy(s2));
    CUDA_CHECK(cudaFree(d_data));
    free(h_init);

    return 0;
}
