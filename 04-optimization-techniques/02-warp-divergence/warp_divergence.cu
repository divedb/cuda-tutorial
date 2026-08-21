#include "helpers.h"
#include "timing.h"

__global__ void no_divergence(float* d_out, const float* d_in, int n) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n) {
        float x = d_in[idx];
        for (int i = 0; i < 10; i++) {
            x = x * 1.01f + 0.5f;
            x = sqrtf(expf(logf(fabsf(x) + 0.001f)));
        }
        d_out[idx] = x;
    }
}

__global__ void divergent_branch(float* d_out, const float* d_in, int n) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n) {
        float x = d_in[idx];
        if (threadIdx.x % 2 == 0) {
            for (int i = 0; i < 10; i++) {
                x = x * 1.01f + 0.5f;
                x = sqrtf(expf(logf(fabsf(x) + 0.001f)));
            }
        } else {
            for (int i = 0; i < 10; i++) {
                x = x * 0.99f - 0.3f;
                x = tanhf(expf(sinf(x)));
            }
        }
        d_out[idx] = x;
    }
}

__global__ void divergent_branch_fixed(float* d_out, const float* d_in, int n) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n) {
        float x = d_in[idx];
        int lane = threadIdx.x & 31;
        if (lane < 16) {
            for (int i = 0; i < 10; i++) {
                x = x * 1.01f + 0.5f;
                x = sqrtf(expf(logf(fabsf(x) + 0.001f)));
            }
        } else {
            for (int i = 0; i < 10; i++) {
                x = x * 0.99f - 0.3f;
                x = tanhf(expf(sinf(x)));
            }
        }
        d_out[idx] = x;
    }
}

int main() {
    int N = 1 << 24;
    size_t bytes = N * sizeof(float);

    float *h_in = new float[N];
    float *h_out = new float[N];
    for (int i = 0; i < N; i++) h_in[i] = (float)(i % 1000) / 100.0f;

    float *d_in, *d_out;
    cudaMalloc(&d_in, bytes);
    cudaMalloc(&d_out, bytes);
    cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice);

    int block_size = 256;
    int grid_size = (N + block_size - 1) / block_size;

    printf("=== Warp Divergence Analysis ===\n");
    printf("N = %d (%zu MB)\n\n", N, bytes / (1024 * 1024));

    GpuTimer timer;

    timer.start();
    no_divergence<<<grid_size, block_size>>>(d_out, d_in, N);
    timer.stop();
    timer.sync();
    float t_no = timer.elapsed_millis();

    timer.start();
    divergent_branch<<<grid_size, block_size>>>(d_out, d_in, N);
    timer.stop();
    timer.sync();
    float t_div = timer.elapsed_millis();

    timer.start();
    divergent_branch_fixed<<<grid_size, block_size>>>(d_out, d_in, N);
    timer.stop();
    timer.sync();
    float t_fixed = timer.elapsed_millis();

    printf("%35s | %s\n", "Kernel", "Time (ms)");
    printf("%35s-+-%s\n", "-----------------------------------", "----------");
    printf("%35s | %9.3f\n", "no_divergence", t_no);
    printf("%35s | %9.3f\n", "divergent_branch", t_div);
    printf("%35s | %9.3f\n", "divergent_branch_fixed", t_fixed);

    printf("\n");
    printf("Warp divergence serializes execution within a warp. Restructure to avoid lane-dependent branches.\n");

    cudaFree(d_in);
    cudaFree(d_out);
    delete[] h_in;
    delete[] h_out;

    return 0;
}
