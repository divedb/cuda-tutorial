#include <cstdio>
#include <cmath>
#include "helpers.h"
#include "timing.h"

#include <cute/tensor_impl.hpp>
#include <cute/algorithm/tensor_algorithms.hpp>
#include <cute/algorithm/functional.hpp>

using namespace cute;

const int N         = 1 << 24;
const int BLOCK_SZ  = 256;

// Kernel 1: CuTe tensor views — same grid/thread mapping as naive
// but uses CuTe's make_tensor to create tensor objects from raw pointers.
__global__ void vec_add_cute_tensor(const float* a, const float* b, float* c, int n) {
    auto tA = make_tensor(a, n);
    auto tB = make_tensor(b, n);
    auto tC = make_tensor(c, n);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        tC(i) = tA(i) + tB(i);
    }
}

// Kernel 2: CuTe transform with plus functor — each thread processes
// multiple elements using CuTe's transform algorithm.
__global__ void vec_add_cute_transform(const float* a, const float* b, float* c, int n) {
    auto tA = make_tensor(a, n);
    auto tB = make_tensor(b, n);
    auto tC = make_tensor(c, n);
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < n; i += stride) {
        // Apply CuTe's transform on single-element subtensors
        auto sA = local_tile(tA, make_shape(_1{}), i);
        auto sB = local_tile(tB, make_shape(_1{}), i);
        auto sC = local_tile(tC, make_shape(_1{}), i);
        transform(sA, sB, sC, plus{});
    }
}

struct float4_add {
    __device__ float4 operator()(float4 a, float4 b) const {
        return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
};

// Kernel 3: CuTe vectorized — 128-bit float4 loads via CuTe tensor views.
__global__ void vec_add_cute_vectorized(const float* a, const float* b, float* c, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int i = tid * 4;
    if (i + 3 >= n) return;
    auto tA = make_tensor(a + i, 4);
    auto tB = make_tensor(b + i, 4);
    auto tC = make_tensor(c + i, 4);
    transform(tA, tB, tC, plus{});
}

int main() {
    size_t bytes = N * sizeof(float);

    float *h_a, *h_b, *h_c_ref, *h_c1, *h_c2, *h_c3;
    h_a     = (float*)malloc(bytes);
    h_b     = (float*)malloc(bytes);
    h_c_ref = (float*)malloc(bytes);
    h_c1    = (float*)malloc(bytes);
    h_c2    = (float*)malloc(bytes);
    h_c3    = (float*)malloc(bytes);

    for (int i = 0; i < N; ++i) {
        h_a[i] = (float)(rand() % 100) / 10.0f;
        h_b[i] = (float)(rand() % 100) / 10.0f;
    }

    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    dim3 block(BLOCK_SZ);
    dim3 grid((N + BLOCK_SZ - 1) / BLOCK_SZ);

    // Warm-up
    vec_add_cute_tensor<<<grid, block>>>(d_a, d_b, d_c, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    GpuTimer timer;
    float ms;

    // 1. CuTe Tensor View
    timer.start();
    vec_add_cute_tensor<<<grid, block>>>(d_a, d_b, d_c, N);
    timer.stop();  timer.sync();
    ms = timer.elapsed_millis();
    printf("CuTe Tensor    : %8.3f ms  %7.2f GB/s\n", ms,
           3.0 * bytes / (ms / 1000.0) / 1e9);
    CUDA_CHECK(cudaMemcpy(h_c1, d_c, bytes, cudaMemcpyDeviceToHost));

    // 2. CuTe Transform
    timer.start();
    vec_add_cute_transform<<<grid, block>>>(d_a, d_b, d_c, N);
    timer.stop();  timer.sync();
    ms = timer.elapsed_millis();
    printf("CuTe Transform : %8.3f ms  %7.2f GB/s\n", ms,
           3.0 * bytes / (ms / 1000.0) / 1e9);
    CUDA_CHECK(cudaMemcpy(h_c2, d_c, bytes, cudaMemcpyDeviceToHost));

    // 3. CuTe Vectorized (128-bit)
    dim3 grid_v((N / 4 + BLOCK_SZ - 1) / BLOCK_SZ);
    timer.start();
    vec_add_cute_vectorized<<<grid_v, block>>>(d_a, d_b, d_c, N);
    timer.stop();  timer.sync();
    ms = timer.elapsed_millis();
    printf("CuTe Vec128    : %8.3f ms  %7.2f GB/s\n", ms,
           3.0 * bytes / (ms / 1000.0) / 1e9);
    CUDA_CHECK(cudaMemcpy(h_c3, d_c, bytes, cudaMemcpyDeviceToHost));

    // Verification
    for (int i = 0; i < N; ++i)
        h_c_ref[i] = h_a[i] + h_b[i];

    auto verify = [&](float* got, const char* name) {
        bool ok = true;
        for (int i = 0; i < N; ++i)
            if (fabsf(got[i] - h_c_ref[i]) > 1e-5f) { ok = false; break; }
        printf("  %s: %s\n", name, ok ? "PASS" : "FAIL");
    };

    printf("\nVerification:\n");
    verify(h_c1, "CuTe Tensor");
    verify(h_c2, "CuTe Transform");
    verify(h_c3, "CuTe Vec128");

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    double theoretical_bw = 2.0 * prop.memoryClockRate * (prop.memoryBusWidth / 8) / 1e6;
    printf("\nTheoretical bandwidth: %.2f GB/s\n", theoretical_bw);

    free(h_a); free(h_b); free(h_c_ref); free(h_c1); free(h_c2); free(h_c3);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);

    return 0;
}
