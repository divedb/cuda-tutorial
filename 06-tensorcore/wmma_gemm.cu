#include <cstdio>
#include <vector>
#include <random>
#include <cmath>

#include <cuda_fp16.h>
#include <mma.h>

#include "helpers.h"
#include "timing.h"

using namespace nvcuda;

namespace
{

    // -------------------------------------------------------------------------
    // WMMA Tensor Core GEMM (FP16 x FP16 -> FP32)
    // -------------------------------------------------------------------------
    // Architecture assumptions:
    //   - SM 7.0+ (Volta). Built with the project default (sm_80) is fine.
    //   - This is the "high-level" Tensor Core API counterpart to
    //     inline_ptx_gemm.cu, which uses raw mma.sync PTX. Both kernels share
    //     the same problem size, host harness shape, and validation logic so
    //     that NCU numbers are directly comparable.
    //
    // Programming model:
    //   nvcuda::wmma exposes one Tensor Core tile as an opaque "fragment"
    //   register-tensor. The programmer never sees per-lane register layout,
    //   ldmatrix, or .trans shuffles. The compiler+driver lower
    //     load_matrix_sync -> ldmatrix.x[1|2|4]
    //     mma_sync          -> mma.sync.aligned.m16n8k16 (x2 on sm_80)
    //     store_matrix_sync -> stmatrix
    //   The cost of this abstraction is reduced control: the fragment layout
    //   is implementation-defined and cannot be reinterpreted, you cannot
    //   fuse custom shuffles with the load, and you cannot schedule loads
    //   against mma.async pipelines. See inline_ptx_gemm.cu for the explicit
    //   alternative and 06-tensorcore/NCU_ANALYSIS.md for the measured impact.
    // -------------------------------------------------------------------------

    // One WMMA op computes a 16x16x16 tile (FP16 in, FP32 accumulate) on sm_80+.
    constexpr int WMMA_M = 16;
    constexpr int WMMA_N = 16;
    constexpr int WMMA_K = 16;

    // CTA tile = 2x2 warp tiles:
    //   2 tiles in M (2 * 16 = 32 rows)
    //   2 tiles in N (2 * 16 = 32 cols)
    // This mirrors the 2x2 warp arrangement in inline_ptx_gemm.cu (32x16 over
    // m16n8k16) so the per-CTA output area is the same order of magnitude and
    // the comparison isolates the API cost rather than the tiling policy.
    constexpr int BLOCK_M = 32;
    constexpr int BLOCK_N = 32;
    constexpr int BLOCK_K = WMMA_K;

    constexpr int WARP_SIZE = 32;
    constexpr int WARPS_PER_CTA = 4;
    constexpr int THREADS_PER_CTA = WARPS_PER_CTA * WARP_SIZE;

    static_assert(BLOCK_M == 2 * WMMA_M, "BLOCK_M must map to 2 warp tiles in M.");
    static_assert(BLOCK_N == 2 * WMMA_N, "BLOCK_N must map to 2 warp tiles in N.");
    static_assert(BLOCK_K == WMMA_K, "BLOCK_K must equal WMMA_K for this tutorial kernel.");

    // Each CTA computes one 32x32 C tile using 4 warps arranged 2x2.
    // Data types:
    //   A: FP16 row-major [M, K]
    //   B: FP16 row-major [K, N]
    //   C: FP32 row-major [M, N]
    //
    // WMMA layout policy:
    //   matrix_a with row_major  -> A[m, k] contiguous in k (ld = K)
    //   matrix_b with row_major  -> B[k, n] contiguous in n (ld = N)
    // Both match our row-major global storage and row-major shared-memory
    // staging, so no transpose / ldmatrix.trans is required from the user.
    __global__ void wmma_gemm(const half *__restrict__ A,
                              const half *__restrict__ B,
                              float *__restrict__ C,
                              int M,
                              int N,
                              int K)
    {
        // smem_A: [BLOCK_M, BLOCK_K] half  (32x16 = 1024 bytes)
        // smem_B: [BLOCK_K, BLOCK_N] half  (16x32 = 1024 bytes)
        // smem_C: [BLOCK_M, BLOCK_N] float (32x32 = 4096 bytes, store staging)
        __shared__ __align__(16) half smem_A[BLOCK_M * BLOCK_K];
        __shared__ __align__(16) half smem_B[BLOCK_K * BLOCK_N];
        __shared__ __align__(16) float smem_C[BLOCK_M * BLOCK_N];

        const int tid = threadIdx.x;
        const int warp_id = tid / WARP_SIZE; // 0..3

        // 2x2 warp arrangement inside the 32x32 CTA tile.
        // Note: WMMA hides per-lane register layout, so lane_id is not needed
        // here (contrast with inline_ptx_gemm.cu, which uses it for ldmatrix
        // addressing and the 2x2 register->global store mapping).
        const int warp_m = warp_id / 2; // 0..1
        const int warp_n = warp_id % 2; // 0..1

        const int block_row = blockIdx.y * BLOCK_M;
        const int block_col = blockIdx.x * BLOCK_N;

        // One accumulator fragment per warp covers a 16x16 FP32 output tile.
        wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_frag;
        wmma::fill_fragment(acc_frag, 0.0f);

        // Loop over K tiles of 16.
        for (int k0 = 0; k0 < K; k0 += BLOCK_K)
        {
            // -----------------------------
            // 1) Global -> Shared staging
            // -----------------------------
            // Cooperatively stage A tile [32x16] (row-major).
            for (int idx = tid; idx < BLOCK_M * BLOCK_K; idx += THREADS_PER_CTA)
            {
                const int r = idx / BLOCK_K;
                const int c = idx % BLOCK_K;
                smem_A[idx] = A[(block_row + r) * K + (k0 + c)];
            }

            // Cooperatively stage B tile [16x32] (row-major).
            for (int idx = tid; idx < BLOCK_K * BLOCK_N; idx += THREADS_PER_CTA)
            {
                const int r = idx / BLOCK_N;
                const int c = idx % BLOCK_N;
                smem_B[idx] = B[(k0 + r) * N + (block_col + c)];
            }

            __syncthreads();

            // ------------------------------------------------
            // 2) Shared -> register fragment via WMMA loader
            // ------------------------------------------------
            // The compiler emits ldmatrix.x4 for A and ldmatrix.x2 for B
            // (no .trans because both fragments are declared row_major and the
            // shared tiles are already row-major). The user does not need to
            // know this; that is the whole point of WMMA.
            wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag;

            const half *warp_A = smem_A + (warp_m * WMMA_M) * BLOCK_K;
            const half *warp_B = smem_B + (warp_n * WMMA_N);

            wmma::load_matrix_sync(a_frag, warp_A, BLOCK_K);
            wmma::load_matrix_sync(b_frag, warp_B, BLOCK_N);

            // ----------------------------------------
            // 3) Tensor Core MMA: D = A * B + C (FP32)
            // ----------------------------------------
            // On sm_80 the compiler lowers this to two mma.sync.m16n8k16
            // instructions back-to-back. The fragment abstraction hides that
            // decomposition entirely.
            wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);

            __syncthreads();
        }

        // -------------------------------------------------------------
        // 4) Accumulator -> Global C via shared-memory staging buffer
        // -------------------------------------------------------------
        // store_matrix_sync requires a contiguous matrix with explicit leading
        // dim. We stage into smem_C, then cooperatively write to global C. The
        // compiler emits stmatrix for the first half of this.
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

    void reference_gemm(const std::vector<half> &A,
                        const std::vector<half> &B,
                        std::vector<float> &C,
                        int M,
                        int N,
                        int K)
    {
        for (int i = 0; i < M; ++i)
        {
            for (int j = 0; j < N; ++j)
            {
                float sum = 0.0f;
                for (int k = 0; k < K; ++k)
                {
                    sum += __half2float(A[i * K + k]) * __half2float(B[k * N + j]);
                }
                C[i * N + j] = sum;
            }
        }
    }

} // namespace

int main()
{
    // Keep dimensions multiple of both WMMA CTA tile (32x32x16) and the MMA
    // kernel's CTA tile (32x16x16) so the same problem drives both binaries.
    const int M = 256;
    const int N = 256;
    const int K = 256;

    if ((M % BLOCK_M) || (N % BLOCK_N) || (K % BLOCK_K))
    {
        printf("Dimension mismatch: this demo expects M%%32==0, N%%32==0, K%%16==0\n");
        return 1;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    printf("=== WMMA Tensor Core GEMM (nvcuda::wmma API) ===\n");
    printf("Detected GPU : %s (cc %d.%d)\n", prop.name, prop.major, prop.minor);
    printf("WMMA tile    : m%dn%dk%d (FP16 -> FP32)\n", WMMA_M, WMMA_N, WMMA_K);
    printf("CTA tile     : %dx%dx%d, warps/CTA=%d\n", BLOCK_M, BLOCK_N, BLOCK_K, WARPS_PER_CTA);

    const size_t bytes_A = static_cast<size_t>(M) * K * sizeof(half);
    const size_t bytes_B = static_cast<size_t>(K) * N * sizeof(half);
    const size_t bytes_C = static_cast<size_t>(M) * N * sizeof(float);

    std::vector<half> h_A(M * K);
    std::vector<half> h_B(K * N);
    std::vector<float> h_C(M * N, 0.0f);
    std::vector<float> h_ref(M * N, 0.0f);

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (int i = 0; i < M * K; ++i)
    {
        h_A[i] = __float2half(dist(rng));
    }
    for (int i = 0; i < K * N; ++i)
    {
        h_B[i] = __float2half(dist(rng));
    }

    half *d_A = nullptr;
    half *d_B = nullptr;
    float *d_C = nullptr;

    CUDA_CHECK(cudaMalloc(&d_A, bytes_A));
    CUDA_CHECK(cudaMalloc(&d_B, bytes_B));
    CUDA_CHECK(cudaMalloc(&d_C, bytes_C));

    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes_B, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_C, 0, bytes_C));

    dim3 block(THREADS_PER_CTA);
    dim3 grid(N / BLOCK_N, M / BLOCK_M);

    // Warmup.
    wmma_gemm<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK_LAST();

    GpuTimer timer;
    timer.start();
    wmma_gemm<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    timer.stop();
    timer.sync();
    CUDA_CHECK_LAST();

    const float elapsed_ms = timer.elapsed_millis();

    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes_C, cudaMemcpyDeviceToHost));
    reference_gemm(h_A, h_B, h_ref, M, N, K);

    float max_abs_err = 0.0f;
    float max_rel_err = 0.0f;
    for (int i = 0; i < M * N; ++i)
    {
        const float abs_err = fabsf(h_C[i] - h_ref[i]);
        const float rel_err = abs_err / (fabsf(h_ref[i]) + 1e-6f);
        max_abs_err = fmaxf(max_abs_err, abs_err);
        max_rel_err = fmaxf(max_rel_err, rel_err);
    }

    const double flops = 2.0 * static_cast<double>(M) * N * K;
    const double tflops = flops / (static_cast<double>(elapsed_ms) * 1e-3) / 1e12;

    printf("Problem size : M=%d N=%d K=%d\n", M, N, K);
    printf("Kernel time  : %.3f ms\n", elapsed_ms);
    printf("Throughput   : %.3f TFLOP/s\n", tflops);
    printf("Max abs err  : %.6f\n", max_abs_err);
    printf("Max rel err  : %.6f\n", max_rel_err);

    const bool pass = max_abs_err < 2e-1f && max_rel_err < 2e-1f;
    printf("Validation   : %s\n", pass ? "PASS" : "FAIL");

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    return pass ? 0 : 1;
}
