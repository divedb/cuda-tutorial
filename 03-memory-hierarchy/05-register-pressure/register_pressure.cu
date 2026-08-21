#include "helpers.h"
#include "timing.h"

// High register usage reduces occupancy because each SM has a fixed
// register file.  When registers spill to local memory, performance
// drops significantly.  Check with --ptxas-options=-v or Nsight
// Compute's occupancy section.

constexpr int N = 1 << 22;
constexpr int BLOCK = 256;

// Minimal register usage: just 2 floats in registers.
__global__ void low_pressure(const float* __restrict__ in,
                             float* __restrict__ out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float a = in[idx];
        float b = in[idx];
        out[idx] = a + b;
    }
}

// Moderate register usage: 32 values kept in registers.
__global__ void medium_pressure(const float* __restrict__ in,
                                float* __restrict__ out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = in[idx] * (float)(i + 1);
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) sum += v[i];
        out[idx] = sum;
    }
}

// High register usage: 128 values forced into registers -> spilling.
__global__ void high_pressure(const float* __restrict__ in,
                              float* __restrict__ out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v[128];
        #pragma unroll
        for (int i = 0; i < 128; ++i) v[i] = in[idx] * (float)(i + 1);
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 128; ++i) sum += v[i];
        out[idx] = sum;
    }
}

int main() {
    print_device_info(0);

    float *d_in, *d_out;
    cudaMalloc(&d_in, N * sizeof(float));
    cudaMalloc(&d_out, N * sizeof(float));
    float* h_in = new float[N];
    for (int i = 0; i < N; ++i) h_in[i] = 1.0f;
    cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice);

    int blocks = (N + BLOCK - 1) / BLOCK;

    struct { const char* name; void (*kernel)(const float*, float*, int); int regs; } kernels[] = {
        {"low_pressure",    low_pressure,    8},
        {"medium_pressure", medium_pressure, 40},
        {"high_pressure",   high_pressure,   130},
    };

    printf("\n=== Register Pressure Effects (N = %d, block = %d) ===\n", N, BLOCK);
    printf("%-20s %-18s %-12s %s\n", "Kernel", "Registers/Thread", "Occupancy", "Time (ms)");
    printf("----------------------------------------------------------------\n");

    for (auto& k : kernels) {
        int min_blocks;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &min_blocks, k.kernel, BLOCK, 0);
        int sm_count;
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0);
        int max_blocks_per_sm = min_blocks;
        int total_active_blocks = min_blocks * sm_count;
        double occupancy = (double)total_active_blocks * BLOCK /
                           (sm_count * 1024.0) * 100.0;

        // Theoretical occupancy assuming unlimited registers
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &min_blocks, k.kernel, BLOCK, 0);
        int max_threads_per_sm;
        cudaDeviceGetAttribute(&max_threads_per_sm,
                               cudaDevAttrMaxThreadsPerMultiProcessor, 0);
        double actual_occupancy = (double)(min_blocks * BLOCK) /
                                  max_threads_per_sm * 100.0;

        GpuTimer t;
        t.start();
        k.kernel<<<blocks, BLOCK>>>(d_in, d_out, N);
        t.stop();
        t.sync();
        float ms = t.elapsed_millis();

        printf("%-20s %-18d %-12.1f %.3f\n",
               k.name, k.regs, actual_occupancy, ms);
    }

    cudaFree(d_in);
    cudaFree(d_out);
    delete[] h_in;
    return 0;
}
