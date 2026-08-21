#include "helpers.h"
#include "timing.h"
#include <cmath>

constexpr int N = 1 << 24;
constexpr int BLOCK = 256;

// Naive global memory reduction: each thread loads one element,
// tree reduction in shared memory.
__global__ void reduction_global(const float* __restrict__ in, float* out) {
    __shared__ float sdata[BLOCK];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    sdata[tid] = (idx < N) ? in[idx] : 0.0f;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = sdata[0];
}

// Shared memory reduction: each thread loads multiple elements via
// grid-stride loop, accumulates in register, then tree reduce in shared memory.
__global__ void reduction_shared(const float* __restrict__ in, float* out) {
    __shared__ float sdata[BLOCK];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    float sum = 0.0f;
    for (int i = idx; i < N; i += gridDim.x * blockDim.x) {
        sum += in[i];
    }
    sdata[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = sdata[0];
}

// Optimized shared memory reduction: same as reduction_shared but uses
// warp shuffle primitives to avoid shared memory accesses for the final
// warp-level reduction.
__global__ void reduction_shared_opt(const float* __restrict__ in, float* out) {
    __shared__ float sdata[BLOCK];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    float sum = 0.0f;
    for (int i = idx; i < N; i += gridDim.x * blockDim.x) {
        sum += in[i];
    }
    sdata[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    if (tid < 32) {
        float warp_sum = sdata[tid];
        warp_sum += __shfl_down_sync(0xFFFFFFFF, warp_sum, 16);
        warp_sum += __shfl_down_sync(0xFFFFFFFF, warp_sum, 8);
        warp_sum += __shfl_down_sync(0xFFFFFFFF, warp_sum, 4);
        warp_sum += __shfl_down_sync(0xFFFFFFFF, warp_sum, 2);
        warp_sum += __shfl_down_sync(0xFFFFFFFF, warp_sum, 1);
        if (tid == 0) {
            out[blockIdx.x] = warp_sum;
            for (int w = 1; w < blockDim.x / 32; ++w) {
                out[blockIdx.x] += sdata[w * 32];
            }
        }
    }
}

int main() {
    print_device_info(0);

    float *d_in, *d_out, *h_ref;
    h_ref = new float[N];
    for (int i = 0; i < N; ++i) h_ref[i] = 1.0f;
    cudaMalloc(&d_in, N * sizeof(float));
    cudaMalloc(&d_out, N / BLOCK * sizeof(float));
    cudaMemcpy(d_in, h_ref, N * sizeof(float), cudaMemcpyHostToDevice);

    int blocks = (N + BLOCK - 1) / BLOCK;

    float ref_sum = 0.0f;
    for (int i = 0; i < N; ++i) ref_sum += h_ref[i];

    struct { const char* name; void (*kernel)(const float*, float*); } kernels[] = {
        {"reduction_global",     reduction_global},
        {"reduction_shared",     reduction_shared},
        {"reduction_shared_opt", reduction_shared_opt},
    };

    printf("\n=== Shared Memory Reduction (N = %d, block = %d) ===\n", N, BLOCK);
    printf("%-22s %-12s %-12s %s\n", "Kernel", "Time (ms)", "Speedup", "Correct?");
    printf("---------------------------------------------------------\n");

    double base_time = 0.0;
    for (auto& k : kernels) {
        GpuTimer t;
        t.start();
        k.kernel<<<blocks, BLOCK>>>(d_in, d_out);
        t.stop();
        t.sync();
        float ms = t.elapsed_millis();

        float* h_out = new float[blocks];
        cudaMemcpy(h_out, d_out, blocks * sizeof(float), cudaMemcpyDeviceToHost);
        float gpu_sum = 0.0f;
        for (int i = 0; i < blocks; ++i) gpu_sum += h_out[i];
        bool correct = fabs(gpu_sum - ref_sum) < 1.0f;
        delete[] h_out;

        if (base_time == 0.0) base_time = ms;
        double speedup = base_time / ms;

        printf("%-22s %-12.3f %-12.2f %s\n", k.name, ms, speedup,
               correct ? "OK" : "FAIL");
    }

    cudaFree(d_in);
    cudaFree(d_out);
    delete[] h_ref;
    return 0;
}
