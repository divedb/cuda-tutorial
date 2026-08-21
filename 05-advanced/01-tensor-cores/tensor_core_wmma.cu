/*
 * Tensor Cores perform D = A * B + C where A/B are half precision
 * and C/D can be half or float. Use nvcuda::wmma for portable WMMA
 * or inline PTX for maximum control. Check nvidia-smi for Tensor Core TFLOPS.
 */
#include "helpers.h"
#include "timing.h"
#include <cuda_fp16.h>
#include <mma.h>
#include <math.h>

using namespace nvcuda;

// FP32 baseline: tiled shared memory matmul
template <int TILE>
__global__ void matmul_fp32(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float s_A[TILE][TILE];
    __shared__ float s_B[TILE][TILE];

    int bx = blockIdx.x, by = blockIdx.y;
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = by * TILE + ty;
    int col = bx * TILE + tx;

    float sum = 0.0f;
    for (int t = 0; t < (K + TILE - 1) / TILE; t++) {
        if (row < M && t * TILE + tx < K)
            s_A[ty][tx] = A[row * K + t * TILE + tx];
        else
            s_A[ty][tx] = 0.0f;
        if (col < N && t * TILE + ty < K)
            s_B[ty][tx] = B[(t * TILE + ty) * N + col];
        else
            s_B[ty][tx] = 0.0f;
        __syncthreads();
        for (int k = 0; k < TILE; k++)
            sum += s_A[ty][k] * s_B[k][tx];
        __syncthreads();
    }
    if (row < M && col < N)
        C[row * N + col] = sum;
}

// WMMA Tensor Core matmul: half inputs, float accumulate
// Each warp computes a 16x16 tile of C using 16x16x16 fragments
__global__ void matmul_wmma(const half* A, const half* B, float* C, int M, int N, int K) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;

    wmma::fill_fragment(c_frag, 0.0f);

    int row = blockIdx.y * 16;
    int col = blockIdx.x * 16;

    for (int k = 0; k < K; k += 16) {
        wmma::load_matrix_sync(a_frag, A + row * (size_t)K + k, K);
        wmma::load_matrix_sync(b_frag, B + k * (size_t)N + col, N);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    wmma::store_matrix_sync(C + row * N + col, c_frag, N, wmma::mem_row_major);
}

int main() {
    int M = 4096, N = 4096, K = 4096;

    cudaDeviceProp props;
    CUDA_CHECK(cudaGetDeviceProperties(&props, 0));
    print_device_info(0);

    size_t bytes = (size_t)M * K * sizeof(float);

    float *h_A = new float[M * K];
    float *h_B = new float[K * N];
    float *h_C_fp32 = new float[M * N];
    float *h_C_wmma = new float[M * N];

    for (int i = 0; i < M * K; i++) h_A[i] = (float)(rand() % 100) / 10.0f;
    for (int i = 0; i < K * N; i++) h_B[i] = (float)(rand() % 100) / 10.0f;

    half *h_A_half = new half[M * K];
    half *h_B_half = new half[K * N];
    for (int i = 0; i < M * K; i++) h_A_half[i] = __float2half(h_A[i]);
    for (int i = 0; i < K * N; i++) h_B_half[i] = __float2half(h_B[i]);

    float *d_A, *d_B, *d_C_fp32, *d_C_wmma;
    half *d_A_half, *d_B_half;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C_fp32, bytes));
    CUDA_CHECK(cudaMalloc(&d_C_wmma, bytes));
    CUDA_CHECK(cudaMalloc(&d_A_half, M * K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_B_half, K * N * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_A_half, h_A_half, M * K * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B_half, h_B_half, K * N * sizeof(half), cudaMemcpyHostToDevice));

    dim3 block_fp32(16, 16);
    dim3 grid_fp32((N + 15) / 16, (M + 15) / 16);
    dim3 block_wmma(32);
    dim3 grid_wmma(N / 16, M / 16);

    // Warmup
    matmul_fp32<16><<<grid_fp32, block_fp32>>>(d_A, d_B, d_C_fp32, M, N, K);
    matmul_wmma<<<grid_wmma, block_wmma>>>(d_A_half, d_B_half, d_C_wmma, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    GpuTimer timer;
    float ops = 2.0f * M * N * K;

    printf("\n=== Tensor Core WMMA Demo (M=N=K=%d) ===\n", M);
    printf("%-25s | %12s | %12s | %12s\n", "Kernel", "Time (ms)", "TFLOPS/s", "Speedup");
    printf("%-25s-+-%12s-+-%12s-+-%12s\n",
           "-------------------------", "------------", "------------", "------------");

    timer.start();
    matmul_fp32<16><<<grid_fp32, block_fp32>>>(d_A, d_B, d_C_fp32, M, N, K);
    timer.stop();
    timer.sync();
    float t_fp32 = timer.elapsed_millis();
    float tflops_fp32 = ops / (t_fp32 / 1000.0f) / 1e12f;
    printf("%-25s | %12.3f | %12.3f | %12s\n", "FP32 Tiled (baseline)", t_fp32, tflops_fp32, "1.00x");

    timer.start();
    matmul_wmma<<<grid_wmma, block_wmma>>>(d_A_half, d_B_half, d_C_wmma, M, N, K);
    timer.stop();
    timer.sync();
    float t_wmma = timer.elapsed_millis();
    float tflops_wmma = ops / (t_wmma / 1000.0f) / 1e12f;
    printf("%-25s | %12.3f | %12.3f | %12.2fx\n", "WMMA (half in, float acc)", t_wmma, tflops_wmma, t_fp32 / t_wmma);

    float theoretical_tflops = (float)props.multiProcessorCount * 4.0f * 256.0f * 2.0f
                              * (float)props.clockRate * 1e3f / 1e12f;
    printf("\nTheoretical Tensor Core TFLOPS (FP16): ~%.1f (check nvidia-smi)\n", theoretical_tflops);
    printf("Achieved Tensor Core utilization:     %.1f%%\n",
           tflops_wmma / theoretical_tflops * 100.0f);

    // Verify: compare FP32 and WMMA results
    CUDA_CHECK(cudaMemcpy(h_C_fp32, d_C_fp32, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_C_wmma, d_C_wmma, bytes, cudaMemcpyDeviceToHost));

    double max_diff = 0.0, max_rel = 0.0;
    for (int i = 0; i < M * N; i++) {
        double diff = fabs((double)h_C_fp32[i] - (double)h_C_wmma[i]);
        double rel = diff / (fabs((double)h_C_fp32[i]) + 1e-10);
        if (diff > max_diff) max_diff = diff;
        if (rel > max_rel) max_rel = rel;
    }
    printf("\nVerification (FP32 vs WMMA): max_abs_diff = %e, max_rel_diff = %e\n",
           max_diff, max_rel);
    printf("Small differences due to half precision in WMMA inputs.\n");

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C_fp32));
    CUDA_CHECK(cudaFree(d_C_wmma));
    CUDA_CHECK(cudaFree(d_A_half));
    CUDA_CHECK(cudaFree(d_B_half));
    delete[] h_A;
    delete[] h_B;
    delete[] h_C_fp32;
    delete[] h_C_wmma;
    delete[] h_A_half;
    delete[] h_B_half;

    return 0;
}
