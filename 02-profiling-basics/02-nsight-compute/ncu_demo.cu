#include "helpers.h"
#include "timing.h"

const int N = 1 << 24;
const int BLOCK_SIZE = 256;
const float A = 2.0f;

__global__ void saxpy_naive(float a, float* x, float* y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        y[idx] = a * x[idx] + y[idx];
    }
}

__global__ void saxpy_unrolled(float a, float* x, float* y, int n) {
    int idx = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < n) {
        y[idx]     = a * x[idx]     + y[idx];
        if (idx + 1 < n) y[idx + 1] = a * x[idx + 1] + y[idx + 1];
        if (idx + 2 < n) y[idx + 2] = a * x[idx + 2] + y[idx + 2];
        if (idx + 3 < n) y[idx + 3] = a * x[idx + 3] + y[idx + 3];
    }
}

__global__ void saxpy_vectorized(float a, float* x, float* y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_n = n / 2;
    if (idx < half_n) {
        float2* x2 = reinterpret_cast<float2*>(x);
        float2* y2 = reinterpret_cast<float2*>(y);
        float2 xv = x2[idx];
        float2 yv = y2[idx];
        yv.x = a * xv.x + yv.x;
        yv.y = a * xv.y + yv.y;
        y2[idx] = yv;
    }
    if (idx == 0 && n % 2) {
        y[n - 1] = a * x[n - 1] + y[n - 1];
    }
}

float measure_bandwidth(float ms, int n) {
    float bytes = 3.0f * n * sizeof(float);
    return (bytes / 1e9f) / (ms / 1e3f);
}

int main() {
    printf("Profiling demo: Nsight Compute micro-benchmarking (SAXPY variants)\n");
    printf("=================================================================\n\n");

    int dev_id = 0;
    CUDA_CHECK(cudaSetDevice(dev_id));
    cudaDeviceProp props;
    CUDA_CHECK(cudaGetDeviceProperties(&props, dev_id));
    print_device_info(dev_id);

    float theoretical_bw = 2.0f * props.memoryClockRate * (props.memoryBusWidth / 8) / 1e6f;
    printf("Theoretical Memory Bandwidth: %.2f GB/s\n\n", theoretical_bw);

    dim3 block(BLOCK_SIZE);
    dim3 grid(get_grid_size(N, BLOCK_SIZE));
    dim3 grid_vec(get_grid_size(N / 2 + 1, BLOCK_SIZE));

    float *d_x, *d_y;
    CUDA_CHECK(cudaMalloc(&d_x, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, N * sizeof(float)));

    float* h_x = (float*)malloc(N * sizeof(float));
    float* h_y = (float*)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) {
        h_x[i] = 1.0f;
        h_y[i] = (float)i;
    }
    CUDA_CHECK(cudaMemcpy(d_x, h_x, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, h_y, N * sizeof(float), cudaMemcpyHostToDevice));

    printf("  %-22s %12s %14s %16s\n", "Kernel", "Time (ms)", "BW (GB/s)", "Fraction of BW");
    printf("  %-22s %12s %14s %16s\n", "------", "---------", "---------", "-------------");

    GpuTimer timer;

    timer.start();
    saxpy_naive<<<grid, block>>>(A, d_x, d_y, N);
    CUDA_CHECK_LAST();
    timer.stop();
    timer.sync();
    float t_naive = timer.elapsed_millis();
    float bw_naive = measure_bandwidth(t_naive, N);
    printf("  %-22s %12.3f %14.2f %15.2f%%\n",
           "saxpy_naive", t_naive, bw_naive, (bw_naive / theoretical_bw) * 100.0f);

    CUDA_CHECK(cudaMemcpy(d_y, h_y, N * sizeof(float), cudaMemcpyHostToDevice));

    timer.start();
    saxpy_unrolled<<<grid, block>>>(A, d_x, d_y, N);
    CUDA_CHECK_LAST();
    timer.stop();
    timer.sync();
    float t_unrolled = timer.elapsed_millis();
    float bw_unrolled = measure_bandwidth(t_unrolled, N);
    printf("  %-22s %12.3f %14.2f %15.2f%%\n",
           "saxpy_unrolled", t_unrolled, bw_unrolled, (bw_unrolled / theoretical_bw) * 100.0f);

    CUDA_CHECK(cudaMemcpy(d_y, h_y, N * sizeof(float), cudaMemcpyHostToDevice));

    timer.start();
    saxpy_vectorized<<<grid_vec, block>>>(A, d_x, d_y, N);
    CUDA_CHECK_LAST();
    timer.stop();
    timer.sync();
    float t_vec = timer.elapsed_millis();
    float bw_vec = measure_bandwidth(t_vec, N);
    printf("  %-22s %12.3f %14.2f %15.2f%%\n",
           "saxpy_vectorized", t_vec, bw_vec, (bw_vec / theoretical_bw) * 100.0f);

    printf("\n");
    printf("  Best bandwidth: %.2f GB/s (%.1f%% of theoretical)\n",
           fmaxf(fmaxf(bw_naive, bw_unrolled), bw_vec),
           (fmaxf(fmaxf(bw_naive, bw_unrolled), bw_vec) / theoretical_bw) * 100.0f);
    printf("  Use Nsight Compute (ncu) to profile each kernel for detailed metrics.\n");

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    free(h_x);
    free(h_y);

    return 0;
}
