#include <cstdio>
#include <cmath>
#include "helpers.h"
#include "timing.h"

const int M = 1024;
const int N = 1024;
const int K = 1024;
const int TILE = 16;          // 16x16 thread blocks

// Naive matrix multiply: one thread per output element, no shared memory
__global__ void matmul_naive(const float* A, const float* B, float* C,
                              int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

int main() {
    size_t bytes_a = M * K * sizeof(float);
    size_t bytes_b = K * N * sizeof(float);
    size_t bytes_c = M * N * sizeof(float);

    // Host buffers
    float *h_A = (float*)malloc(bytes_a);
    float *h_B = (float*)malloc(bytes_b);
    float *h_C = (float*)malloc(bytes_c);

    // Random init
    for (int i = 0; i < M * K; ++i) h_A[i] = (float)(rand() % 100) / 10.0f;
    for (int i = 0; i < K * N; ++i) h_B[i] = (float)(rand() % 100) / 10.0f;

    // Device buffers
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes_a));
    CUDA_CHECK(cudaMalloc(&d_B, bytes_b));
    CUDA_CHECK(cudaMalloc(&d_C, bytes_c));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes_a, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes_b, cudaMemcpyHostToDevice));

    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    printf("Grid: %d x %d blocks, Block: %d x %d threads\n",
           grid.x, grid.y, block.x, block.y);

    // Warm-up
    matmul_naive<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Benchmark
    GpuTimer timer;
    timer.start();
    matmul_naive<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    timer.stop();  timer.sync();
    float ms = timer.elapsed_millis();

    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes_c, cudaMemcpyDeviceToHost));

    // Spot-check correctness (10 random elements)
    bool ok = true;
    for (int check = 0; check < 10; ++check) {
        int r = rand() % M;
        int c = rand() % N;
        float expected = 0.0f;
        for (int k = 0; k < K; ++k) {
            expected += h_A[r * K + k] * h_B[k * N + c];
        }
        if (fabsf(h_C[r * N + c] - expected) > 1.0f) { // loose tolerance due to FP accumulation order
            ok = false;
        }
    }
    printf("Verification: %s\n", ok ? "PASS" : "FAIL");

    // FLOPS calculation
    // Each of the M*N*K inner iterations does one multiply + one add = 2 FLOPs
    double flops       = 2.0 * M * N * K;
    double elapsed_s   = ms / 1000.0;
    double gflops      = flops / elapsed_s / 1e9;
    double tflops      = flops / elapsed_s / 1e12;

    printf("\nM = N = K = %d\n", M);
    printf("Time:           %8.3f ms\n", ms);
    printf("FLOPS:          %8.2f GFLOP/s\n", gflops);
    printf("              = %8.2f TFLOP/s\n", tflops);

    // Roofline compute intensity (FLOPs / bytes transferred)
    // Each output element reads M*K A-elements and K*N B-elements and writes M*N C-elements
    double compute_intensity = (double)(M * N * K) / (double)(M * K + K * N + M * N);
    printf("\nRoofline analysis hint:\n");
    printf("  Compute intensity = M*N*K / (M*K + K*N + M*N) = %.2f FLOP/byte\n",
           compute_intensity);

    // Cleanup
    free(h_A); free(h_B); free(h_C);
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);

    return 0;
}
