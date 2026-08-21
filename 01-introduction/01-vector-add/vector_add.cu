#include <cstdio>
#include <cmath>
#include "helpers.h"
#include "timing.h"

const int N         = 1 << 24;   // 16,777,216 elements
const int BLOCK_SZ  = 256;

// ----------------------------------------------------------------
// Kernel 1 — naive: one thread per element
// ----------------------------------------------------------------
__global__ void vec_add_naive(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

// ----------------------------------------------------------------
// Kernel 2 — __ldg(): fetch through the read-only data cache
// ----------------------------------------------------------------
__global__ void vec_add_ldg(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = __ldg(&a[i]) + __ldg(&b[i]);
    }
}

// ----------------------------------------------------------------
// Kernel 3 — vectorized int4 loads (128-bit / 4 floats per thread)
// ----------------------------------------------------------------
__global__ void vec_add_int4(const float* a, const float* b, float* c, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int i   = tid * 4;            // first float index for this thread
    if (i + 3 < n) {
        // Cast pointers to int4 for 128-bit wide loads
        const int4* a4 = reinterpret_cast<const int4*>(a);
        const int4* b4 = reinterpret_cast<const int4*>(b);
        int4*       c4 = reinterpret_cast<int4*>(c);

        int4 va = a4[tid];
        int4 vb = b4[tid];

        // Convert int-bits back to float, add, store
        float4 fa = make_float4(__int_as_float(va.x), __int_as_float(va.y),
                                __int_as_float(va.z), __int_as_float(va.w));
        float4 fb = make_float4(__int_as_float(vb.x), __int_as_float(vb.y),
                                __int_as_float(vb.z), __int_as_float(vb.w));

        int4 vc;
        vc.x = __float_as_int(fa.x + fb.x);
        vc.y = __float_as_int(fa.y + fb.y);
        vc.z = __float_as_int(fa.z + fb.z);
        vc.w = __float_as_int(fa.w + fb.w);

        c4[tid] = vc;
    }
}

// ----------------------------------------------------------------
int main() {
    size_t bytes = N * sizeof(float);

    // Host buffers
    float *h_a, *h_b, *h_c1, *h_c2, *h_c3;
    h_a   = (float*)malloc(bytes);
    h_b   = (float*)malloc(bytes);
    h_c1  = (float*)malloc(bytes);
    h_c2  = (float*)malloc(bytes);
    h_c3  = (float*)malloc(bytes);

    // Random initialisation
    for (int i = 0; i < N; ++i) {
        h_a[i] = (float)(rand() % 100) / 10.0f;
        h_b[i] = (float)(rand() % 100) / 10.0f;
    }

    // Device buffers
    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    dim3 block(BLOCK_SZ);
    dim3 grid((N + BLOCK_SZ - 1) / BLOCK_SZ);

    // ---- warm-up ----
    vec_add_naive<<<grid, block>>>(d_a, d_b, d_c, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    GpuTimer timer;
    float ms;

    // ---- 1. Naive ----
    timer.start();
    vec_add_naive<<<grid, block>>>(d_a, d_b, d_c, N);
    timer.stop();  timer.sync();
    ms = timer.elapsed_millis();
    printf("Naive kernel  : %8.3f ms\n", ms);
    CUDA_CHECK(cudaMemcpy(h_c1, d_c, bytes, cudaMemcpyDeviceToHost));

    // ---- 2. __ldg() ----
    timer.start();
    vec_add_ldg<<<grid, block>>>(d_a, d_b, d_c, N);
    timer.stop();  timer.sync();
    float ms_ldg = timer.elapsed_millis();
    printf("__ldg kernel  : %8.3f ms\n", ms_ldg);
    CUDA_CHECK(cudaMemcpy(h_c2, d_c, bytes, cudaMemcpyDeviceToHost));

    // ---- 3. int4 vectorized ----
    dim3 grid_int4((N / 4 + BLOCK_SZ - 1) / BLOCK_SZ);
    timer.start();
    vec_add_int4<<<grid_int4, block>>>(d_a, d_b, d_c, N);
    timer.stop();  timer.sync();
    float ms_int4 = timer.elapsed_millis();
    printf("int4 kernel   : %8.3f ms\n", ms_int4);
    CUDA_CHECK(cudaMemcpy(h_c3, d_c, bytes, cudaMemcpyDeviceToHost));

    // ---- Verification ----
    bool ok1 = true, ok2 = true, ok3 = true;
    for (int i = 0; i < N; ++i) {
        float expected = h_a[i] + h_b[i];
        if (fabsf(h_c1[i] - expected) > 1e-5f) ok1 = false;
        if (fabsf(h_c2[i] - expected) > 1e-5f) ok2 = false;
        if (fabsf(h_c3[i] - expected) > 1e-5f) ok3 = false;
    }
    printf("\nVerification:\n");
    printf("  Naive : %s\n", ok1 ? "PASS" : "FAIL");
    printf("  __ldg : %s\n", ok2 ? "PASS" : "FAIL");
    printf("  int4  : %s\n", ok3 ? "PASS" : "FAIL");

    // ---- Bandwidth ----
    double total_bytes = 3.0 * bytes;   // read A + read B + write C
    printf("\nAchieved bandwidth:\n");
    printf("  Naive : %7.2f GB/s\n", total_bytes / (ms     / 1000.0) / 1e9);
    printf("  __ldg : %7.2f GB/s\n", total_bytes / (ms_ldg / 1000.0) / 1e9);
    printf("  int4  : %7.2f GB/s\n", total_bytes / (ms_int4/ 1000.0) / 1e9);

    // Theoretical peak (from device properties)
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    double theoretical_bw = 2.0 * prop.memoryClockRate * (prop.memoryBusWidth / 8) / 1e6;
    printf("\nTheoretical bandwidth: %.2f GB/s\n", theoretical_bw);

    // Cleanup
    free(h_a); free(h_b); free(h_c1); free(h_c2); free(h_c3);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);

    return 0;
}
