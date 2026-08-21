#include "helpers.h"
#include "timing.h"

__global__ void saxpy_kernel(float* y, const float* x, float a, int n) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n) {
        y[idx] = a * x[idx] + y[idx];
    }
}

int main() {
    int N = 1 << 26;
    size_t bytes = N * sizeof(float);
    float a = 2.0f;
    int block_size = 256;
    int grid_size = (N + block_size - 1) / block_size;

    float *h_x[4], *h_y[4];
    float *d_x[4], *d_y[4];

    for (int i = 0; i < 4; i++) {
        cudaHostAlloc(&h_x[i], bytes, cudaHostAllocDefault);
        cudaHostAlloc(&h_y[i], bytes, cudaHostAllocDefault);
        for (int j = 0; j < N; j++) {
            h_x[i][j] = (float)j;
            h_y[i][j] = (float)(j * 2);
        }
        cudaMalloc(&d_x[i], bytes);
        cudaMalloc(&d_y[i], bytes);
    }

    printf("=== Stream Demo: Concurrent Kernel Execution ===\n");
    printf("N = %d per array, %d arrays, %.2f MB total\n\n", N, 4, 4.0f * 2.0f * bytes / (1024.0f * 1024.0f));

    printf("Version A: Sequential execution (no streams)\n");
    GpuTimer timer_seq;
    timer_seq.start();
    for (int i = 0; i < 4; i++) {
        cudaMemcpy(d_x[i], h_x[i], bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_y[i], h_y[i], bytes, cudaMemcpyHostToDevice);
        saxpy_kernel<<<grid_size, block_size>>>(d_y[i], d_x[i], a, N);
        cudaMemcpy(h_y[i], d_y[i], bytes, cudaMemcpyDeviceToHost);
    }
    timer_seq.stop();
    timer_seq.sync();
    float t_seq = timer_seq.elapsed_millis();
    printf("  Time: %.3f ms\n", t_seq);

    printf("\nVersion B: Streamed execution (4 streams)\n");
    cudaStream_t streams[4];
    for (int i = 0; i < 4; i++) {
        cudaStreamCreate(&streams[i]);
    }

    GpuTimer timer_str;
    timer_str.start();
    for (int i = 0; i < 4; i++) {
        cudaMemcpyAsync(d_x[i], h_x[i], bytes, cudaMemcpyHostToDevice, streams[i]);
        cudaMemcpyAsync(d_y[i], h_y[i], bytes, cudaMemcpyHostToDevice, streams[i]);
        saxpy_kernel<<<grid_size, block_size, 0, streams[i]>>>(d_y[i], d_x[i], a, N);
        cudaMemcpyAsync(h_y[i], d_y[i], bytes, cudaMemcpyDeviceToHost, streams[i]);
    }
    cudaDeviceSynchronize();
    timer_str.stop();
    timer_str.sync();
    float t_str = timer_str.elapsed_millis();
    printf("  Time: %.3f ms\n", t_str);

    float speedup = t_seq / t_str;
    printf("\n=== Speedup Diagram ===\n");
    printf("  Sequential:  %9.3f ms | ", t_seq);
    for (int i = 0; i < 50; i++) printf("#");
    printf("\n");
    printf("  Streamed:    %9.3f ms | ", t_str);
    int bar_len = (int)(50.0f / speedup);
    if (bar_len < 1) bar_len = 1;
    for (int i = 0; i < bar_len; i++) printf("#");
    printf("\n");
    printf("\n  Speedup: %.2fx\n", speedup);

    printf("\nStreams enable overlap of kernel execution and memory transfers. Check with `nsys profile`.\n");

    for (int i = 0; i < 4; i++) {
        cudaStreamDestroy(streams[i]);
        cudaFree(d_x[i]);
        cudaFree(d_y[i]);
        cudaFreeHost(h_x[i]);
        cudaFreeHost(h_y[i]);
    }

    return 0;
}
