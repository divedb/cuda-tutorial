#include <cstdio>
#include <vector>
#include <random>
#include <cmath>

#include <cuda_fp16.h>

#include "helpers.h"
#include "timing.h"

namespace
{

    // Tensor Core instruction tile shape for Ampere HMMA (FP16 x FP16 -> FP32).
    constexpr int MMA_M = 16;
    constexpr int MMA_N = 8;
    constexpr int MMA_K = 16;

    // CTA tile = 2x2 warp tiles:
    //   2 tiles in M (2 * 16 = 32 rows)
    //   2 tiles in N (2 *  8 = 16 cols)
    constexpr int BLOCK_M = 32;
    constexpr int BLOCK_N = 16;
    constexpr int BLOCK_K = 16;

    constexpr int WARP_SIZE = 32;
    constexpr int WARPS_PER_CTA = 4;
    constexpr int THREADS_PER_CTA = WARPS_PER_CTA * WARP_SIZE;

    static_assert(BLOCK_M == 2 * MMA_M, "BLOCK_M must map to 2 warp tiles in M.");
    static_assert(BLOCK_N == 2 * MMA_N, "BLOCK_N must map to 2 warp tiles in N.");
    static_assert(BLOCK_K == MMA_K, "This tutorial kernel uses one MMA depth per K step.");

    __device__ __forceinline__ uint32_t smem_u32addr(const void *ptr)
    {
        return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    }

    // One CTA computes one 32x16 C tile.
    // Data types:
    //   A: FP16 row-major [M, K]
    //   B: FP16 row-major [K, N]
    //   C: FP32 row-major [M, N]
    //
    // PTX math instruction:
    //   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
    // means:
    //   D(16x8, f32) = A(16x16, f16, row-major) * B(16x8, f16, col-major) + C(16x8, f32)
    //
    // Because B in global memory is row-major, we use ldmatrix with .trans to present B
    // as col-major to mma.sync.
    __global__ void ampere_inline_ptx_gemm(const half *__restrict__ A,
                                           const half *__restrict__ B,
                                           float *__restrict__ C,
                                           int M,
                                           int N,
                                           int K)
    {
        __shared__ __align__(16) half smem_A[BLOCK_M * BLOCK_K]; // [32,16]
        __shared__ __align__(16) half smem_B[BLOCK_K * BLOCK_N]; // [16,16]

        const int tid = threadIdx.x;
        const int warp_id = tid / WARP_SIZE; // 0..3
        const int lane_id = tid % WARP_SIZE; // 0..31

        // 2x2 warp arrangement within CTA tile.
        const int warp_m = warp_id / 2; // 0..1
        const int warp_n = warp_id % 2; // 0..1

        const int block_row = blockIdx.y * BLOCK_M;
        const int block_col = blockIdx.x * BLOCK_N;

        // Each lane owns 4 FP32 accumulators for one m16n8 tile.
        float acc[4] = {0.f, 0.f, 0.f, 0.f};

        // Loop over K tiles of 16.
        for (int k0 = 0; k0 < K; k0 += BLOCK_K)
        {
            // -----------------------------
            // 1) Global -> Shared staging
            // -----------------------------
            // Cooperatively stage A tile [32x16].
            for (int idx = tid; idx < BLOCK_M * BLOCK_K; idx += THREADS_PER_CTA)
            {
                const int r = idx / BLOCK_K;
                const int c = idx % BLOCK_K;
                smem_A[idx] = A[(block_row + r) * K + (k0 + c)];
            }

            // Cooperatively stage B tile [16x16].
            for (int idx = tid; idx < BLOCK_K * BLOCK_N; idx += THREADS_PER_CTA)
            {
                const int r = idx / BLOCK_N;
                const int c = idx % BLOCK_N;
                smem_B[idx] = B[(k0 + r) * N + (block_col + c)];
            }

            __syncthreads();

            // ------------------------------------------------
            // 2) Shared -> Registers using ldmatrix fragments
            // ------------------------------------------------
            // Warp-local A tile base [16x16] inside CTA A tile.
            const half *warp_A = smem_A + (warp_m * MMA_M) * BLOCK_K;

            // Warp-local B tile base [16x8] inside CTA B tile.
            const half *warp_B = smem_B + (warp_n * MMA_N);

            // ldmatrix address mapping for A (m16n8k16 uses A as two 8x16 slices).
            // lane_id % 16 selects one of 16 rows.
            // lane_id / 16 selects first or second 8-column chunk.
            const int a_row = lane_id % 16;
            const int a_col = (lane_id / 16) * 8;
            const half *lane_ptr_A = warp_A + a_row * BLOCK_K + a_col;

            // ldmatrix address mapping for B with .trans.
            // We fetch two 8x8 tiles stacked along K, then transpose on load so mma
            // sees B in col-major layout.
            const int b_row = lane_id % 16;
            const int b_col = (lane_id / 16) * 8;
            const half *lane_ptr_B = warp_B + b_row * BLOCK_N + b_col;

            uint32_t a_frag[4];
            uint32_t b_frag[2];

            // PTX: ldmatrix.sync.aligned.m8n8.x4.shared.b16
            // - sync: warp-synchronous operation.
            // - aligned: shared-memory rows must meet alignment requirements.
            // - m8n8.x4: load four 8x8 half matrices (collectively A fragment for m16n8k16).
            // - shared.b16: source is shared memory with 16-bit elements.
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a_frag[0]), "=r"(a_frag[1]), "=r"(a_frag[2]), "=r"(a_frag[3])
                : "r"(smem_u32addr(lane_ptr_A)));

            // PTX: ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16
            // - x2: load two 8x8 half matrices (B fragment for m16n8k16).
            // - trans: transpose each 8x8 while loading, converting row-major smem
            //   into the col-major fragment layout expected by mma.sync ... row.col.
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                : "=r"(b_frag[0]), "=r"(b_frag[1])
                : "r"(smem_u32addr(lane_ptr_B)));

            // -------------------------------------------
            // 3) Tensor Core MMA: D = A * B + C (FP32)
            // -------------------------------------------
            // PTX: mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
            // - m16n8k16: one Tensor Core operation computes a 16x8 output tile.
            // - row.col: A fragment interpreted row-major, B fragment col-major.
            // - f32.f16.f16.f32: accumulators/output are FP32, inputs are FP16.
            // - {acc...} appears in both destination and source to express fused MAC.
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

        // -------------------------------------------------------------
        // 4) Register fragment -> Global C write-back (row-major FP32)
        // -------------------------------------------------------------
        // For m16n8k16, each lane owns 4 FP32 values arranged as a 2x2 micro-tile:
        //   lane_group = lane_id / 4   -> selects one of 8 row groups.
        //   lane_quad  = lane_id % 4   -> selects 2-column pair within 8 columns.
        //   acc[0], acc[1] map to row lane_group, columns {2*lane_quad, 2*lane_quad+1}
        //   acc[2], acc[3] map to row lane_group+8, same two columns.
        // Combined across 32 lanes, this covers one 16x8 warp tile.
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
    // Keep dimensions multiple of Tensor Core tile and CTA tile for this tutorial kernel.
    const int M = 256;
    const int N = 256;
    const int K = 256;

    if ((M % BLOCK_M) || (N % BLOCK_N) || (K % BLOCK_K))
    {
        printf("Dimension mismatch: this demo expects M%%32==0, N%%16==0, K%%16==0\n");
        return 1;
    }

    const size_t bytes_A = static_cast<size_t>(M) * K * sizeof(half);
    const size_t bytes_B = static_cast<size_t>(K) * N * sizeof(half);
    const size_t bytes_C = static_cast<size_t>(M) * N * sizeof(float);

    std::vector<half> h_A(M * K);
    std::vector<half> h_B(K * N);
    std::vector<float> h_C(M * N, 0.0f);
    std::vector<float> h_ref(M * N, 0.0f);

    std::mt19937 rng(42);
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
    ampere_inline_ptx_gemm<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK_LAST();

    GpuTimer timer;
    timer.start();
    ampere_inline_ptx_gemm<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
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

    printf("=== Ampere Inline PTX Tensor Core GEMM ===\n");
    printf("Problem size: M=%d N=%d K=%d\n", M, N, K);
    printf("CTA tile: %dx%dx%d, warps/CTA=%d\n", BLOCK_M, BLOCK_N, BLOCK_K, WARPS_PER_CTA);
    printf("Kernel time: %.3f ms\n", elapsed_ms);
    printf("Throughput : %.3f TFLOP/s\n", tflops);
    printf("Max abs err: %.6f\n", max_abs_err);
    printf("Max rel err: %.6f\n", max_rel_err);

    // FP16 input + FP32 accumulation usually matches this tolerance for random data.
    const bool pass = max_abs_err < 2e-1f && max_rel_err < 2e-1f;
    printf("Validation : %s\n", pass ? "PASS" : "FAIL");

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    return pass ? 0 : 1;
}
