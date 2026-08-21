#include <cstdio>
#include <vector>
#include <random>
#include <cmath>

#include <cuda_fp16.h>

#include "helpers.h"
#include "timing.h"

namespace
{

    // -----------------------------------------------------------------------------
    // Hopper WGMMA tutorial kernel (FP16 x FP16 -> FP32)
    // -----------------------------------------------------------------------------
    // Architecture assumptions:
    // 1) Requires NVIDIA Hopper SM90a+ for wgmma.mma_async PTX instructions.
    // 2) Requires CUDA 12.2+ (recommended 12.3+) for stable WGMMA toolchain support.
    // 3) Compile with architecture target that enables SM90a instructions, e.g.:
    //      nvcc -O3 -std=c++17 -arch=sm_90a hopper_wgmma_gemm.cu -o hopper_wgmma_gemm
    //
    // This file is intentionally guarded so it still compiles when the project default
    // is built for a non-Hopper architecture (e.g., sm_80). On non-SM90a builds,
    // the kernel body becomes a no-op placeholder and main() prints requirements.
    // -----------------------------------------------------------------------------

    constexpr int WARP_SIZE = 32;
    constexpr int WARPS_PER_WARPGROUP = 4;
    constexpr int THREADS_PER_CTA = WARPS_PER_WARPGROUP * WARP_SIZE; // 128 threads

    // One WGMMA op computes a 64x8x16 tile.
    constexpr int WGMMA_M = 64;
    constexpr int WGMMA_N = 8;
    constexpr int WGMMA_K = 16;

    // One CTA == one warpgroup == one output tile for this minimal tutorial kernel.
    constexpr int BLOCK_M = WGMMA_M;
    constexpr int BLOCK_N = WGMMA_N;
    constexpr int BLOCK_K = WGMMA_K;

    __device__ __forceinline__ uint32_t smem_u32addr(const void *ptr)
    {
        return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    __device__ __forceinline__ uint64_t make_wgmma_smem_desc(const half *smem_ptr,
                                                             int leading_bytes,
                                                             int stride_bytes,
                                                             int layout_type = 1)
    {
        // GMMA descriptor bit fields (SM90):
        //   bits [0:13]   = start address >> 4
        //   bits [16:29]  = leading byte offset >> 4
        //   bits [32:45]  = stride  byte offset >> 4
        //   bits [62:63]  = layout type (0 interleave, 1 swizzle-128B, 2 swizzle-64B, 3 swizzle-32B)
        // We use layout_type=1 (128B swizzle), which is the canonical fast path for GMMA shared tiles.
        uint64_t desc = 0;
        const uint32_t addr = smem_u32addr(smem_ptr);

        desc |= static_cast<uint64_t>((addr >> 4) & 0x3FFFu);
        desc |= static_cast<uint64_t>(((leading_bytes >> 4) & 0x3FFFu)) << 16;
        desc |= static_cast<uint64_t>(((stride_bytes >> 4) & 0x3FFFu)) << 32;
        desc |= static_cast<uint64_t>(layout_type & 0x3) << 62;

        return desc;
    }

    __device__ __forceinline__ void mbarrier_init(uint64_t *bar, int expected_threads)
    {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                     :
                     : "r"(smem_u32addr(bar)), "r"(expected_threads));
#endif
    }

    __device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t *bar, uint32_t bytes)
    {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                     :
                     : "r"(smem_u32addr(bar)), "r"(bytes));
#endif
    }

    __device__ __forceinline__ void mbarrier_arrive(uint64_t *bar)
    {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n"
                     :
                     : "r"(smem_u32addr(bar)));
#endif
    }

    __device__ __forceinline__ void mbarrier_wait_parity(uint64_t *bar, int phase)
    {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile(
            "{\n"
            ".reg .pred p;\n"
            "L_WAIT_%=: \n"
            "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
            "@!p bra L_WAIT_%=;\n"
            "}\n"
            :
            : "r"(smem_u32addr(bar)), "r"(phase)
            : "memory");
#endif
    }
#endif

    __global__ void hopper_wgmma_gemm(const half *__restrict__ A,
                                      const half *__restrict__ B,
                                      float *__restrict__ C,
                                      int M,
                                      int N,
                                      int K)
    {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        __shared__ __align__(128) half smem_A[BLOCK_M * BLOCK_K]; // 64x16
        __shared__ __align__(128) half smem_B[BLOCK_K * BLOCK_N]; // 16x8

        const int tid = threadIdx.x;
        const int warp_id = tid / WARP_SIZE; // 0..3 inside the warpgroup
        const int lane_id = tid % WARP_SIZE;

        const int block_row = blockIdx.y * BLOCK_M;
        const int block_col = blockIdx.x * BLOCK_N;

        // Each thread gets 4 FP32 accumulators for m64n8k16.
        // Across the warpgroup (128 threads), this covers 64*8 = 512 outputs.
        float acc[4] = {0.f, 0.f, 0.f, 0.f};

        // K loop. The cooperative stores are synchronous in this introductory
        // kernel; the separate Hopper TMA demo shows transaction barriers and
        // an actual asynchronous copy pipeline.
        for (int k0 = 0; k0 < K; k0 += BLOCK_K)
        {
            // -----------------------------------------------------------------
            // 1) Global -> Shared staging (cooperative copy for tutorial clarity)
            // -----------------------------------------------------------------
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

            // ------------------------------------------------------------------
            // 2) Build WGMMA shared-memory descriptors for A and B source tiles
            // ------------------------------------------------------------------
            // Descriptor interpretation is controlled by the Major immediate bits
            // in the WGMMA instruction (tnspA, tnspB below).
            //
            // For this didactic kernel we use:
            //   A as Major::MN (tnspA = 1)
            //   B as Major::K  (tnspB = 0)
            // and provide byte strides consistent with row-major smem tiles.
            const uint64_t desc_a = make_wgmma_smem_desc(
                smem_A,
                static_cast<int>(sizeof(half)),           // leading byte offset
                static_cast<int>(BLOCK_K * sizeof(half)), // stride byte offset
                1);

            const uint64_t desc_b = make_wgmma_smem_desc(
                smem_B,
                static_cast<int>(BLOCK_N * sizeof(half)), // leading byte offset
                static_cast<int>(sizeof(half)),           // stride byte offset
                1);

            // ------------------------------------------------------------------
            // 3) WGMMA async issue and completion protocol
            // ------------------------------------------------------------------
            // wgmma.fence.sync.aligned:
            //   Warpgroup-scope fence that makes operand state visible before issuing
            //   one or more asynchronous wgmma.mma_async instructions.
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");

            // wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16:
            //   Computes one 64x8x16 Tensor Core matrix multiply-accumulate.
            //   Destination: 4 FP32 accumulators per thread in this warpgroup.
            //   Sources: A/B described by shared-memory GMMA descriptors.
            //
            // PTX operand meaning:
            //   {%0..%3}  -> per-thread accumulator registers (C and D)
            //   %4, %5    -> A and B GMMA descriptors
            //   p         -> predicate (scaleD != 0), here always true so accumulation enabled
            //   %7,%8,%9,%10 -> scaleA, scaleB, tnspA, tnspB immediate controls
            asm volatile(
                "{\n"
                ".reg .pred p;\n"
                "setp.ne.b32 p, %6, 0;\n"
                "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 "
                "{%0, %1, %2, %3}, %4, %5, p, %7, %8, %9, %10;\n"
                "}\n"
                : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                : "l"(desc_a), "l"(desc_b), "r"(1),
                  "n"(1),  // scaleA = +1
                  "n"(1),  // scaleB = +1
                  "n"(1),  // tnspA = Major::MN
                  "n"(0)); // tnspB = Major::K

            // wgmma.commit_group.sync.aligned:
            //   Finalizes the current batch of issued async WGMMA instructions.
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");

            // wgmma.wait_group.sync.aligned 0:
            //   Waits until all outstanding groups are complete before consuming acc[].
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");

            __syncthreads();
        }

        // ------------------------------------------------------------------
        // 4) Write back accumulator fragment to global C (row-major)
        // ------------------------------------------------------------------
        // A practical per-warp mapping for 16x8 fragments, stacked by warp_id in M.
        // warp_id selects one 16-row slice inside the full 64x8 tile.
        const int lane_group = lane_id / 4;
        const int lane_quad = lane_id % 4;

        const int c_row0 = block_row + warp_id * 16 + lane_group;
        const int c_row1 = c_row0 + 8;
        const int c_col0 = block_col + lane_quad * 2;

        if (c_row1 < M && (c_col0 + 1) < N)
        {
            C[c_row0 * N + c_col0 + 0] = acc[0];
            C[c_row0 * N + c_col0 + 1] = acc[1];
            C[c_row1 * N + c_col0 + 0] = acc[2];
            C[c_row1 * N + c_col0 + 1] = acc[3];
        }
#else
        // Non-Hopper fallback path to keep this file compilable in sm80 builds.
        (void)A;
        (void)B;
        (void)C;
        (void)M;
        (void)N;
        (void)K;
#endif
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
    const int M = 256;
    const int N = 256;
    const int K = 256;

    if ((M % BLOCK_M) || (N % BLOCK_N) || (K % BLOCK_K))
    {
        printf("Dimension mismatch: expected M%%64==0, N%%8==0, K%%16==0\n");
        return 1;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    printf("=== Hopper WGMMA Tensor Core GEMM (inline PTX) ===\n");
    printf("Detected GPU: %s (cc %d.%d)\n", prop.name, prop.major, prop.minor);
    printf("This kernel requires compile target sm_90a and runtime Hopper SM90a+.\n");
    printf("Build example: nvcc -O3 -std=c++17 -arch=sm_90a 06-tensorcore/hopper_wgmma_gemm.cu -Icommon -o bin/06-tensorcore/hopper_wgmma_gemm\n");

    // If runtime device is not Hopper, skip execution with clear guidance.
    if (prop.major < 9)
    {
        printf("Skipping execution: current GPU is not Hopper-class.\n");
        return 0;
    }

    const size_t bytes_A = static_cast<size_t>(M) * K * sizeof(half);
    const size_t bytes_B = static_cast<size_t>(K) * N * sizeof(half);
    const size_t bytes_C = static_cast<size_t>(M) * N * sizeof(float);

    std::vector<half> h_A(M * K);
    std::vector<half> h_B(K * N);
    std::vector<float> h_C(M * N, 0.0f);
    std::vector<float> h_ref(M * N, 0.0f);

    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (int i = 0; i < M * K; ++i)
        h_A[i] = __float2half(dist(rng));
    for (int i = 0; i < K * N; ++i)
        h_B[i] = __float2half(dist(rng));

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

    GpuTimer timer;
    timer.start();
    hopper_wgmma_gemm<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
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

    printf("Problem size: M=%d N=%d K=%d\n", M, N, K);
    printf("Kernel time : %.3f ms\n", elapsed_ms);
    printf("Throughput  : %.3f TFLOP/s\n", tflops);
    printf("Max abs err : %.6f\n", max_abs_err);
    printf("Max rel err : %.6f\n", max_rel_err);
    const bool passed = std::isfinite(max_abs_err) && max_abs_err < 0.1f;
    printf("WGMMA GEMM: %s\n", passed ? "PASSED" : "FAILED");

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    return passed ? 0 : 1;
}
