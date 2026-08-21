#include "helpers.h"
#include "timing.h"
#include <math.h>

const int N = 1 << 22;
const int BLOCK_SIZE = 256;
const float A = 1.5f;

__global__ void mem_bound_kernel(float a, float* x, float* y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        y[idx] = a * x[idx] + y[idx];
    }
}

__global__ void compute_bound_kernel(float* data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = data[idx];
        for (int i = 0; i < 100; i++) {
            v = sinf(cosf(v * 0.5f + 0.1f)) * cosf(sinf(v * 0.3f + 0.7f));
            v = expf(logf(fabsf(v) + 0.01f) * 0.5f);
        }
        data[idx] = v;
    }
}

__global__ void latency_bound_kernel(float* data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = 256;
    if (idx < n) {
        float v = 0.0f;
        for (int i = idx; i < n; i += stride) {
            v += data[i];
        }
        data[idx] = v;
    }
}

__global__ void divergence_kernel(float* data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = data[idx];
        if (threadIdx.x % 2 == 0) {
            for (int i = 0; i < 50; i++) {
                v = sinf(cosf(v * 0.3f + 0.5f));
            }
        } else {
            for (int i = 0; i < 50; i++) {
                v = cosf(sinf(v * 0.7f + 0.2f));
            }
        }
        data[idx] = v;
    }
}

int main() {
    printf("Profiling demo: Common Bottleneck Analysis\n");
    printf("=========================================\n\n");

    int dev_id = 0;
    CUDA_CHECK(cudaSetDevice(dev_id));
    print_device_info(dev_id);

    int sm_count;
    CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev_id));

    dim3 block(BLOCK_SIZE);
    dim3 grid(get_grid_size(N, BLOCK_SIZE));

    float *d_x, *d_y, *d_data;
    CUDA_CHECK(cudaMalloc(&d_x, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_data, N * sizeof(float)));

    float* h_val = (float*)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) {
        h_val[i] = (float)(i % 100) / 100.0f;
    }
    CUDA_CHECK(cudaMemcpy(d_x, h_val, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, h_val, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_data, h_val, N * sizeof(float), cudaMemcpyHostToDevice));

    printf("  %-24s %14s %-24s\n", "Kernel Name", "Time (ms)", "Bottleneck Type");
    printf("  %-24s %14s %-24s\n", "-----------", "---------", "---------------");

    GpuTimer timer;

    timer.start();
    mem_bound_kernel<<<grid, block>>>(A, d_x, d_y, N);
    CUDA_CHECK_LAST();
    timer.stop();
    timer.sync();
    float t_mem = timer.elapsed_millis();
    printf("  %-24s %14.3f %-24s\n", "mem_bound_kernel", t_mem,
           "Memory-bound (BW)");

    float bw = 3.0f * N * sizeof(float) / 1e9f / (t_mem / 1e3f);
    printf("  %38s %.1f GB/s effective BW\n", "", bw);
    printf("  %38s High occupancy helps hide memory latency.\n", "");
    printf("  %38s Profiler: high mem throughput, low compute utilization.\n\n", "");

    timer.start();
    compute_bound_kernel<<<grid, block>>>(d_data, N);
    CUDA_CHECK_LAST();
    timer.stop();
    timer.sync();
    float t_comp = timer.elapsed_millis();
    printf("  %-24s %14.3f %-24s\n", "compute_bound_kernel", t_comp,
           "Compute-bound (ALU)");

    printf("  %38s Occupancy limited by register usage.\n", "");
    printf("  %38s Profiler: high compute utilization, low mem throughput.\n\n", "");

    CUDA_CHECK(cudaMemcpy(d_data, h_val, N * sizeof(float), cudaMemcpyHostToDevice));

    timer.start();
    latency_bound_kernel<<<grid, block>>>(d_data, N);
    CUDA_CHECK_LAST();
    timer.stop();
    timer.sync();
    float t_lat = timer.elapsed_millis();
    printf("  %-24s %14.3f %-24s\n", "latency_bound_kernel", t_lat,
           "Latency-bound (cache)");

    printf("  %38s Strided access causes L1/L2 cache misses.\n", "");
    printf("  %38s Profiler: low mem throughput, high L1 miss rate.\n\n", "");

    CUDA_CHECK(cudaMemcpy(d_data, h_val, N * sizeof(float), cudaMemcpyHostToDevice));

    timer.start();
    divergence_kernel<<<grid, block>>>(d_data, N);
    CUDA_CHECK_LAST();
    timer.stop();
    timer.sync();
    float t_div = timer.elapsed_millis();
    printf("  %-24s %14.3f %-24s\n", "divergence_kernel", t_div,
           "Warp divergence");

    printf("  %38s Half the warp is idle on each branch.\n", "");
    printf("  %38s Profiler: low warp execution efficiency.\n\n", "");

    printf("  Summary:\n");
    printf("  ==============================================================\n");
    printf("  Use Nsight Systems for high-level bottleneck identification\n");
    printf("  and Nsight Compute for detailed kernel-level analysis.\n");

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_data));
    free(h_val);

    return 0;
}
