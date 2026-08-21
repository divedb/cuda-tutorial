#include "helpers.h"
#include "timing.h"

// Coalesced memory access is critical for bandwidth utilization.
// Strided access wastes bandwidth proportional to stride.
// See this in Nsight Compute's Memory Workload analysis.

constexpr int N = 1 << 24;
constexpr int BLOCK = 256;

__global__ void reduce_sum_strided(const float* __restrict__ in, float* out,
                                   int stride, int n) {
    __shared__ float sdata[BLOCK];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    float sum = 0.0f;
    int limit = n / stride;
    for (int i = idx; i < limit; i += gridDim.x * blockDim.x) {
        sum += in[i * stride];
    }
    sdata[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = sdata[0];
}

__device__ uint32_t hash(uint32_t x) {
    x = ((x >> 16) ^ x) * 0x45d9f3b;
    x = ((x >> 16) ^ x) * 0x45d9f3b;
    x = (x >> 16) ^ x;
    return x;
}

__global__ void reduce_sum_random(const float* __restrict__ in, float* out,
                                  int n) {
    __shared__ float sdata[BLOCK];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    uint32_t seed = idx;
    float sum = 0.0f;
    int limit = n;
    for (int i = idx; i < limit; i += gridDim.x * blockDim.x) {
        int pos = hash(seed++) % n;
        sum += in[pos];
    }
    sdata[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = sdata[0];
}

float benchmark(int stride, const float* d_in, float* d_out, int blocks) {
    GpuTimer t;
    t.start();
    if (stride == 0) {
        reduce_sum_random<<<blocks, BLOCK>>>(d_in, d_out, N);
    } else {
        reduce_sum_strided<<<blocks, BLOCK>>>(d_in, d_out, stride, N);
    }
    t.stop();
    t.sync();
    return t.elapsed_millis();
}

int main() {
    print_device_info(0);

    cudaDeviceProp props;
    cudaGetDeviceProperties(&props, 0);
    double peak_bw = 2.0 * props.memoryClockRate * (props.memoryBusWidth / 8) / 1e6;

    float *d_in, *d_out;
    float* h_in = new float[N];
    for (int i = 0; i < N; ++i) h_in[i] = 1.0f;
    cudaMalloc(&d_in, N * sizeof(float));
    cudaMalloc(&d_out, N / BLOCK * sizeof(float));
    cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice);

    int blocks = (N + BLOCK - 1) / BLOCK;

    printf("\n=== Global Memory Bandwidth (read-only sum reduction) ===\n");
    printf("N = %d floats (%zu MB)\n", N, N * sizeof(float) / 1024 / 1024);
    printf("%-10s %-18s %s\n", "Stride", "Bandwidth (GB/s)", "% of Peak");
    printf("--------------------------------------------------\n");

    int strides[] = {1, 2, 4, 8, 16, 32, 64, 128};
    for (int s : strides) {
        float ms = benchmark(s, d_in, d_out, blocks);
        double bytes = (double)N / s * sizeof(float);
        double bw = bytes / (ms * 1e-3) / 1e9;
        printf("%-10d %-18.2f %.1f%%\n", s, bw, (bw / peak_bw) * 100.0);
    }

    {
        float ms = benchmark(0, d_in, d_out, blocks);
        double bytes = (double)N * sizeof(float);
        double bw = bytes / (ms * 1e-3) / 1e9;
        printf("%-10s %-18.2f %.1f%%\n", "random", bw, (bw / peak_bw) * 100.0);
    }

    cudaFree(d_in);
    cudaFree(d_out);
    delete[] h_in;
    return 0;
}
