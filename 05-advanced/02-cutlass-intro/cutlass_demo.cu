/*
 * CUTLASS is a collection of CUDA C++ template abstractions for GEMM
 * operations. It provides building blocks for implementing efficient matrix
 * computations at all levels of the memory hierarchy.
 *
 * Key concepts:
 *   - Epilogue: output computation (bias, activation, scaling)
 *   - Prologue: input preparation (layout conversions, packing)
 *   - Mainloop: tiled GEMM with hierarchical decomposition
 *     (CTA tile -> Warp tile -> Thread tile -> Instruction tile)
 *
 * CUTLASS GEMM API (conceptual):
 *   using Gemm = cutlass::gemm::device::Gemm<
 *       half, cutlass::layout::RowMajor,      // ElementA, LayoutA
 *       half, cutlass::layout::RowMajor,       // ElementB, LayoutB
 *       float, cutlass::layout::RowMajor,      // ElementC, LayoutC
 *       float, cutlass::arch::OpClassTensorOp, // ElementAccumulator, Operator
 *       cutlass::arch::Sm80                    // Architecture
 *   >;
 *   Gemm gemm;
 *   gemm({{M, N, K}, {A, lda}, {B, ldb}, {C, ldc}, {D, ldd}, {alpha, beta}});
 *
 * Building with CUTLASS:
 *   git clone https://github.com/NVIDIA/cutlass.git
 *   nvcc -O3 -arch=sm_80 -std=c++17 -I/path/to/cutlass/include \
 *        -I/path/to/cutlass/tools/util/include \
 *        cutlass_demo.cu -o cutlass_demo
 *
 * Download: git clone https://github.com/NVIDIA/cutlass.git
 * Install: CUTLASS is header-only (includes). No build needed for headers.
 *          Build tests/profiler with: cmake -B build && make -C build -j
 */
#include "helpers.h"
#include "timing.h"
#include <math.h>

// Tiled matmul (baseline) — copied from 04-optimization-techniques/tiled_matmul.cu
template <int TILE>
__global__ void matmul_tiled(const float* A, const float* B, float* C, int M, int N, int K) {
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

int main() {
    int M = 2048, N = 2048, K = 2048;

    printf("=== CUTLASS Demonstration ===\n\n");
    printf("CUTLASS is a collection of CUDA C++ template abstractions for GEMM operations.\n");
    printf("It provides building blocks for implementing efficient matrix computations\n");
    printf("at all levels of the memory hierarchy.\n\n");

    // Baseline: tiled matrix multiply (same as earlier tutorial)
    size_t bytes_A = M * K * sizeof(float);
    size_t bytes_B = K * N * sizeof(float);
    size_t bytes_C = M * N * sizeof(float);

    float *h_A = new float[M * K];
    float *h_B = new float[K * N];
    float *h_C = new float[M * N];

    for (int i = 0; i < M * K; i++) h_A[i] = (float)(rand() % 100) / 10.0f;
    for (int i = 0; i < K * N; i++) h_B[i] = (float)(rand() % 100) / 10.0f;

    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes_A));
    CUDA_CHECK(cudaMalloc(&d_B, bytes_B));
    CUDA_CHECK(cudaMalloc(&d_C, bytes_C));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes_B, cudaMemcpyHostToDevice));

    float ops = 2.0f * M * N * K;
    GpuTimer timer;

    printf("Baseline performance (tiled 16x16 matmul):\n");
    printf("  M=%d, N=%d, K=%d\n", M, N, K);

    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16);

    timer.start();
    matmul_tiled<16><<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    timer.stop();
    timer.sync();
    float t = timer.elapsed_millis();
    float tflops = ops / (t / 1000.0f) / 1e12f;
    printf("  Time: %.3f ms, TFLOPS/s: %.3f\n\n", t, tflops);

    // Verify
    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes_C, cudaMemcpyDeviceToHost));
    float check = 0.0f;
    for (int i = 0; i < M * N; i++) check += h_C[i] * h_C[i];
    printf("  Output checksum: %f (verify no errors)\n\n", check);

    // CUTLASS tutorial info
    printf("--- CUTLASS Usage ---\n");
    printf("To use CUTLASS: see comments at top of file\n\n");
    printf("CUTLASS provides:\n");
    printf("  - Hierarchical GEMM: CTA -> Warp -> Thread -> Instruction tiles\n");
    printf("  - Epilogue fusion: bias, ReLU, GELU, scaling without extra kernel\n");
    printf("  - Support for: FP32, FP16, BF16, TF32, INT8, sub-byte types\n");
    printf("  - Tensor Core and SIMT strategies\n");
    printf("  - CUTLASS 3.x: new SM90 collective API for Hopper+ architectures\n\n");

    printf("Sample CUTLASS build command:\n");
    printf("  nvcc -O3 -arch=sm_80 -std=c++17 ");
    printf("-I/usr/local/cutlass/include \\\n");
    printf("       cutlass_demo.cu -o cutlass_demo\n");

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;

    return 0;
}
