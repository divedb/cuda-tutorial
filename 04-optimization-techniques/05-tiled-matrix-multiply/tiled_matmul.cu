#include "helpers.h"
#include "timing.h"

__global__ void matmul_naive(const float* A, const float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

template <int TILE_WIDTH>
__global__ void matmul_tiled(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float s_A[TILE_WIDTH][TILE_WIDTH];
    __shared__ float s_B[TILE_WIDTH][TILE_WIDTH];

    int bx = blockIdx.x, by = blockIdx.y;
    int tx = threadIdx.x, ty = threadIdx.y;

    int row = by * TILE_WIDTH + ty;
    int col = bx * TILE_WIDTH + tx;

    float sum = 0.0f;
    for (int t = 0; t < (K + TILE_WIDTH - 1) / TILE_WIDTH; t++) {
        if (row < M && t * TILE_WIDTH + tx < K) {
            s_A[ty][tx] = A[row * K + t * TILE_WIDTH + tx];
        } else {
            s_A[ty][tx] = 0.0f;
        }

        if (col < N && t * TILE_WIDTH + ty < K) {
            s_B[ty][tx] = B[(t * TILE_WIDTH + ty) * N + col];
        } else {
            s_B[ty][tx] = 0.0f;
        }
        __syncthreads();

        for (int k = 0; k < TILE_WIDTH; k++) {
            sum += s_A[ty][k] * s_B[k][tx];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

int main() {
    int M = 2048, N = 2048, K = 2048;
    size_t bytes_A = M * K * sizeof(float);
    size_t bytes_B = K * N * sizeof(float);
    size_t bytes_C = M * N * sizeof(float);

    float *h_A = new float[M * K];
    float *h_B = new float[K * N];
    float *h_C = new float[M * N];

    for (int i = 0; i < M * K; i++) h_A[i] = (float)(rand() % 100) / 10.0f;
    for (int i = 0; i < K * N; i++) h_B[i] = (float)(rand() % 100) / 10.0f;

    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, bytes_A);
    cudaMalloc(&d_B, bytes_B);
    cudaMalloc(&d_C, bytes_C);
    cudaMemcpy(d_A, h_A, bytes_A, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bytes_B, cudaMemcpyHostToDevice);

    printf("=== Tiled Matrix Multiplication ===\n");
    printf("M = %d, N = %d, K = %d\n\n", M, N, K);
    printf("%15s | %10s | %12s | %15s\n", "Tile Size", "Time (ms)", "TFLOPS/s", "Speedup vs Naive");
    printf("%15s-+-%10s-+-%12s-+-%15s\n", "---------------", "----------", "------------", "---------------");

    float ops = 2.0f * M * N * K;

    GpuTimer timer;
    float t_naive;

    {
        dim3 block(16, 16);
        dim3 grid((N + 15) / 16, (M + 15) / 16);
        timer.start();
        matmul_naive<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
        timer.stop();
        timer.sync();
        t_naive = timer.elapsed_millis();
        float tflops = ops / (t_naive / 1000.0f) / 1e12f;
        printf("%15s | %10.3f | %12.3f | %15s\n", "Naive", t_naive, tflops, "1.00x");
    }

    {
        dim3 block(16, 16);
        dim3 grid((N + 15) / 16, (M + 15) / 16);
        timer.start();
        matmul_tiled<16><<<grid, block>>>(d_A, d_B, d_C, M, N, K);
        timer.stop();
        timer.sync();
        float t_16 = timer.elapsed_millis();
        float tflops = ops / (t_16 / 1000.0f) / 1e12f;
        printf("%15s | %10.3f | %12.3f | %14.2fx\n", "Tiled 16x16", t_16, tflops, t_naive / t_16);
    }

    {
        dim3 block(32, 32);
        dim3 grid((N + 31) / 32, (M + 31) / 32);
        timer.start();
        matmul_tiled<32><<<grid, block>>>(d_A, d_B, d_C, M, N, K);
        timer.stop();
        timer.sync();
        float t_32 = timer.elapsed_millis();
        float tflops = ops / (t_32 / 1000.0f) / 1e12f;
        printf("%15s | %10.3f | %12.3f | %14.2fx\n", "Tiled 32x32", t_32, tflops, t_naive / t_32);
    }

    printf("\n");
    printf("Tiled multiplication exploits shared memory to reduce global memory traffic. Each tile of A and B is loaded cooperatively by a block and reused TILE_WIDTH times.\n");

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;

    return 0;
}
