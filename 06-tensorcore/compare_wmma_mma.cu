#include <cstdio>
#include <vector>
#include <random>
#include <cmath>
#include <string>

#include <cuda_fp16.h>
#include <mma.h>

#include "helpers.h"
#include "timing.h"

using namespace nvcuda;

namespace
{

    // =====================================================================
    // Side-by-side WMMA-vs-MMA comparison harness.
    // =====================================================================
    //
    // This file intentionally contains BOTH kernels so that:
    //   1. They are compiled in the same translation unit under the same
    //      -O3 / -arch flags (no accidental skew from different toolchain
    //      invocations).
    //   2. NCU can profile both kernels back-to-back from one binary, with
    //      identical host inputs, so Tensor Core utilization / memory
    //      throughput numbers are directly comparable.
    //
    // Problem size is chosen to be a multiple of both CTA tile shapes so
    // the same A/B inputs drive both kernels:
    //   - WMMA CTA tile: 32x32x16 (wmma m16n16k16, 2x2 warps)
    //   - MMA  CTA tile: 32x16x16 (mma m16n8k16,  2x2 warps)
    // For M=N=K=256: WMMA grid = (8,8),  MMA grid = (16,8).
    //
    // See 06-tensorcore/NCU_ANALYSIS.md for the interpretation framework.
    // =====================================================================

    constexpr int WARP_SIZE = 32;
    constexpr int WARPS_PER_CTA = 4;
    constexpr int THREADS_PER_CTA = WARPS_PER_CTA * WARP_SIZE;

    // ---------------------------------------------------------------------
    // Kernel A: WMMA (high-level nvcuda::wmma API, m16n16k16)
    // ---------------------------------------------------------------------
    // Identical logic to wmma_gemm.cu. Repeated here so the comparison
    // binary is self-contained.
    namespace wmma_variant
    {
        constexpr int WMMA_M = 16;
        constexpr int WMMA_N = 16;
        constexpr int WMMA_K = 16;

        constexpr int BLOCK_M = 32;
        constexpr int BLOCK_N = 32;
        constexpr int BLOCK_K = WMMA_K;

        __global__ void gemm(const half *__restrict__ A,
                             const half *__restrict__ B,
                             float *__restrict__ C,
                             int M,
                             int N,
                             int K)
        {
            __shared__ __align__(16) half smem_A[BLOCK_M * BLOCK_K];
            __shared__ __align__(16) half smem_B[BLOCK_K * BLOCK_N];
            __shared__ __align__(16) float smem_C[BLOCK_M * BLOCK_N];

            const int tid = threadIdx.x;
            const int warp_id = tid / WARP_SIZE;
            const int warp_m = warp_id / 2;
            const int warp_n = warp_id % 2;

            const int block_row = blockIdx.y * BLOCK_M;
            const int block_col = blockIdx.x * BLOCK_N;

            wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_frag;
            wmma::fill_fragment(acc_frag, 0.0f);

            for (int k0 = 0; k0 < K; k0 += BLOCK_K)
            {
                for (int idx = tid; idx < BLOCK_M * BLOCK_K; idx += THREADS_PER_CTA)
                {
                    const int r = idx / BLOCK_K;
                    const int c = idx % BLOCK_K;
                    smem_A[idx] = A[(block_row + r) * K + (k0 + c)];
                }
                for (int idx = tid; idx < BLOCK_K * BLOCK_N; idx += THREADS_PER_CTA)
                {
                    const int r = idx / BLOCK_N;
                    const int c = idx % BLOCK_N;
                    smem_B[idx] = B[(k0 + r) * N + (block_col + c)];
                }
                __syncthreads();

                wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag;

                wmma::load_matrix_sync(a_frag, smem_A + (warp_m * WMMA_M) * BLOCK_K, BLOCK_K);
                wmma::load_matrix_sync(b_frag, smem_B + (warp_n * WMMA_N), BLOCK_N);
                wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);

                __syncthreads();
            }

            float *warp_C = smem_C + (warp_m * WMMA_M) * BLOCK_N + (warp_n * WMMA_N);
            wmma::store_matrix_sync(warp_C, acc_frag, BLOCK_N, wmma::mem_row_major);
            __syncthreads();

            for (int idx = tid; idx < BLOCK_M * BLOCK_N; idx += THREADS_PER_CTA)
            {
                const int r = idx / BLOCK_N;
                const int c = idx % BLOCK_N;
                C[(block_row + r) * N + (block_col + c)] = smem_C[idx];
            }
        }
    } // namespace wmma_variant

    // ---------------------------------------------------------------------
    // Kernel B: MMA (low-level inline PTX, mma.sync.aligned.m16n8k16)
    // ---------------------------------------------------------------------
    // Identical logic to inline_ptx_gemm.cu. Repeated here so the comparison
    // binary is self-contained. The crucial contrast with wmma_variant is
    // that we explicitly:
    //   - compute per-lane shared-memory addresses,
    //   - issue ldmatrix.x4 / ldmatrix.x2.trans ourselves,
    //   - issue mma.sync with explicit register operands,
    //   - map registers to global C ourselves at the end.
    // ---------------------------------------------------------------------
    namespace mma_variant
    {
        constexpr int MMA_M = 16;
        constexpr int MMA_N = 8;
        constexpr int MMA_K = 16;

        constexpr int BLOCK_M = 32;
        constexpr int BLOCK_N = 16;
        constexpr int BLOCK_K = MMA_K;

        __device__ __forceinline__ uint32_t smem_u32addr(const void *ptr)
        {
            return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
        }

        __global__ void gemm(const half *__restrict__ A,
                             const half *__restrict__ B,
                             float *__restrict__ C,
                             int M,
                             int N,
                             int K)
        {
            __shared__ __align__(16) half smem_A[BLOCK_M * BLOCK_K]; // [32,16]
            __shared__ __align__(16) half smem_B[BLOCK_K * BLOCK_N]; // [16,16]

            const int tid = threadIdx.x;
            const int warp_id = tid / WARP_SIZE;
            const int lane_id = tid % WARP_SIZE;

            const int warp_m = warp_id / 2; // 0..1
            const int warp_n = warp_id % 2; // 0..1

            const int block_row = blockIdx.y * BLOCK_M;
            const int block_col = blockIdx.x * BLOCK_N;

            float acc[4] = {0.f, 0.f, 0.f, 0.f};

            for (int k0 = 0; k0 < K; k0 += BLOCK_K)
            {
                for (int idx = tid; idx < BLOCK_M * BLOCK_K; idx += THREADS_PER_CTA)
                {
                    const int r = idx / BLOCK_K;
                    const int c = idx % BLOCK_K;
                    smem_A[idx] = A[(block_row + r) * K + (k0 + c)];
                }
                for (int idx = tid; idx < BLOCK_K * BLOCK_N; idx += THREADS_PER_CTA)
                {
                    const int r = idx / BLOCK_N;
                    const int c = idx % BLOCK_N;
                    smem_B[idx] = B[(k0 + r) * N + (block_col + c)];
                }
                __syncthreads();

                const half *warp_A = smem_A + (warp_m * MMA_M) * BLOCK_K;
                const half *warp_B = smem_B + (warp_n * MMA_N);

                const int a_row = lane_id % 16;
                const int a_col = (lane_id / 16) * 8;
                const half *lane_ptr_A = warp_A + a_row * BLOCK_K + a_col;

                const int b_row = lane_id % 16;
                const int b_col = (lane_id / 16) * 8;
                const half *lane_ptr_B = warp_B + b_row * BLOCK_N + b_col;

                uint32_t a_frag[4];
                uint32_t b_frag[2];

                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_frag[0]), "=r"(a_frag[1]), "=r"(a_frag[2]), "=r"(a_frag[3])
                    : "r"(smem_u32addr(lane_ptr_A)));

                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(b_frag[0]), "=r"(b_frag[1])
                    : "r"(smem_u32addr(lane_ptr_B)));

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, "
                    "{%4, %5, %6, %7}, "
                    "{%8, %9}, "
                    "{%0, %1, %2, %3};\n"
                    : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                    : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]),
                      "r"(b_frag[0]), "r"(b_frag[1]));

                __syncthreads();
            }

            const int lane_group = lane_id / 4;
            const int lane_quad = lane_id % 4;

            const int c_row0 = block_row + warp_m * MMA_M + lane_group;
            const int c_row1 = c_row0 + 8;
            const int c_col0 = block_col + warp_n * MMA_N + lane_quad * 2;

            C[c_row0 * N + c_col0 + 0] = acc[0];
            C[c_row0 * N + c_col0 + 1] = acc[1];
            C[c_row1 * N + c_col0 + 0] = acc[2];
            C[c_row1 * N + c_col0 + 1] = acc[3];
        }
    } // namespace mma_variant

    // ---------------------------------------------------------------------
    // Host-side helpers
    // ---------------------------------------------------------------------
    void reference_gemm(const std::vector<half> &A,
                        const std::vector<half> &B,
                        std::vector<float> &C,
                        int M, int N, int K)
    {
        for (int i = 0; i < M; ++i)
            for (int j = 0; j < N; ++j)
            {
                float sum = 0.0f;
                for (int k = 0; k < K; ++k)
                    sum += __half2float(A[i * K + k]) * __half2float(B[k * N + j]);
                C[i * N + j] = sum;
            }
    }

    struct KernelResult
    {
        std::string name;
        float elapsed_ms = 0.0f;
        double tflops = 0.0;
        float max_abs_err = 0.0f;
        float max_rel_err = 0.0f;
        bool pass = false;
    };

    float validate(const std::vector<float> &c,
                   const std::vector<float> &ref)
    {
        float max_abs_err = 0.0f;
        float max_rel_err = 0.0f;
        for (size_t i = 0; i < c.size(); ++i)
        {
            const float abs_err = fabsf(c[i] - ref[i]);
            const float rel_err = abs_err / (fabsf(ref[i]) + 1e-6f);
            max_abs_err = fmaxf(max_abs_err, abs_err);
            max_rel_err = fmaxf(max_rel_err, rel_err);
        }
        return max_abs_err;
    }

} // namespace

int main()
{
    // Smallest common multiple of both CTA tiles (WMMA 32x32x16, MMA 32x16x16).
    const int M = 256;
    const int N = 256;
    const int K = 256;

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    const size_t bytes_A = static_cast<size_t>(M) * K * sizeof(half);
    const size_t bytes_B = static_cast<size_t>(K) * N * sizeof(half);
    const size_t bytes_C = static_cast<size_t>(M) * N * sizeof(float);

    std::vector<half> h_A(M * K);
    std::vector<half> h_B(K * N);
    std::vector<float> h_ref(M * N, 0.0f);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int i = 0; i < M * K; ++i)
        h_A[i] = __float2half(dist(rng));
    for (int i = 0; i < K * N; ++i)
        h_B[i] = __float2half(dist(rng));

    reference_gemm(h_A, h_B, h_ref, M, N, K);

    half *d_A = nullptr;
    half *d_B = nullptr;
    float *d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, bytes_A));
    CUDA_CHECK(cudaMalloc(&d_B, bytes_B));
    CUDA_CHECK(cudaMalloc(&d_C, bytes_C));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes_B, cudaMemcpyHostToDevice));

    const double flops = 2.0 * static_cast<double>(M) * N * K;

    auto run_kernel = [&](auto kernel,
                          int block_m, int block_n, int block_k,
                          const char *name) -> KernelResult
    {
        dim3 block(THREADS_PER_CTA);
        dim3 grid(N / block_n, M / block_m);

        // Warmup
        kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK_LAST();

        GpuTimer timer;
        timer.start();
        kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
        timer.stop();
        timer.sync();
        CUDA_CHECK_LAST();

        std::vector<float> h_C(M * N, 0.0f);
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes_C, cudaMemcpyDeviceToHost));

        const float max_abs = validate(h_C, h_ref);
        const float ms = timer.elapsed_millis();

        KernelResult r;
        r.name = name;
        r.elapsed_ms = ms;
        r.tflops = flops / (static_cast<double>(ms) * 1e-3) / 1e12;
        r.max_abs_err = max_abs;
        r.pass = max_abs < 2e-1f;
        return r;
    };

    printf("=== WMMA vs MMA GEMM Comparison ===\n");
    printf("GPU          : %s (cc %d.%d, %d SMs)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    printf("Problem size : M=N=K=%d (FLOPs = %.0f)\n", M, flops);
    printf("Precision    : FP16 inputs, FP32 accumulate\n\n");

    auto res_wmma = run_kernel(wmma_variant::gemm,
                               wmma_variant::BLOCK_M,
                               wmma_variant::BLOCK_N,
                               wmma_variant::BLOCK_K,
                               "WMMA m16n16k16");
    auto res_mma = run_kernel(mma_variant::gemm,
                              mma_variant::BLOCK_M,
                              mma_variant::BLOCK_N,
                              mma_variant::BLOCK_K,
                              "MMA  m16n8k16 ");

    printf("%-18s | %10s | %12s | %10s | %8s\n",
           "Kernel", "Time (ms)", "TFLOP/s", "Abs err", "Status");
    printf("%-18s-+-%10s-+-%12s-+-%10s-+-%8s\n",
           "------------------", "----------", "------------", "----------", "--------");
    auto print_row = [](const KernelResult &r)
    {
        printf("%-18s | %10.4f | %12.4f | %10.6f | %8s\n",
               r.name.c_str(), r.elapsed_ms, r.tflops, r.max_abs_err,
               r.pass ? "PASS" : "FAIL");
    };
    print_row(res_wmma);
    print_row(res_mma);

    if (res_wmma.elapsed_ms > 0.0f && res_mma.elapsed_ms > 0.0f)
    {
        const float speedup = res_wmma.elapsed_ms / res_mma.elapsed_ms;
        printf("\nSpeedup (WMMA time / MMA time): %.3fx\n", speedup);
        printf("  > 1.0 = MMA is faster; < 1.0 = WMMA is faster.\n");
        printf("  For this didactic kernel (no double-buffering, no K-unroll),\n");
        printf("  expect WMMA and MMA to be within a few percent because both are\n");
        printf("  dominated by the same shared->register load latency. Use NCU to\n");
        printf("  see where each kernel actually spends its cycles:\n");
        printf("    make compare_wmma_mma && ./scripts/profile_ncu_wmma_vs_mma.sh\n");
    }

    // Approximate peak Tensor Core TFLOPS for FP16 on this GPU.
    // (4 Tensor Core pipes per SM * 256 FP16 FMA/cycle * 2 for MAC * clock)
    const double peak_tflops = static_cast<double>(prop.multiProcessorCount) *
                               4.0 * 256.0 * 2.0 *
                               static_cast<double>(prop.clockRate) * 1e3 / 1e12;
    printf("\nTheoretical FP16 Tensor Core peak (approx): %.1f TFLOP/s\n", peak_tflops);
    if (peak_tflops > 0)
    {
        printf("  WMMA achieves: %.2f%% of peak\n", res_wmma.tflops / peak_tflops * 100.0);
        printf("  MMA  achieves: %.2f%% of peak\n", res_mma.tflops / peak_tflops * 100.0);
    }

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    const bool all_pass = res_wmma.pass && res_mma.pass;
    return all_pass ? 0 : 1;
}
