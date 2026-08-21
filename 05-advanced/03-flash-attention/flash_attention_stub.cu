/*
 * FlashAttention concepts:
 *
 * Standard attention: O = softmax(Q * K^T / sqrt(d)) * V
 *   - Computes full NxN attention matrix S = Q*K^T in HBM (global memory)
 *   - Reads S back for softmax, writes P = softmax(S) to HBM
 *   - Reads P back for O = P*V
 *   - Memory: O(N^2 + Nd) — quadratic in sequence length N
 *
 * FlashAttention (Dao et al., 2022):
 *   - Fuses the attention computation to avoid large intermediate matrices
 *   - Processes Q, K, V in tiles that fit in fast on-chip SRAM (shared memory)
 *   - Online softmax (safe softmax) enables tiling without materializing full S
 *   - Each tile: load Q_block, K_block, V_block; compute partial S, update O
 *   - Memory: O(Nd) — linear in N, no N^2 intermediate
 *   - Key insight: recompute attention in backward pass to save memory
 *
 * This file implements standard (baseline) attention for comparison.
 */

#include "helpers.h"
#include "timing.h"
#include <math.h>

// Baseline attention: one block per query, uses shared memory for QK^T scores
__global__ void attention_baseline(const float* Q, const float* K, const float* V,
                                   float* O, int N, int d) {
    extern __shared__ float s_S[];

    int i = blockIdx.x;
    if (i >= N) return;

    if (threadIdx.x == 0) {
        float scale = 1.0f / sqrtf((float)d);

        // QK^T: compute scores S[i][j] = Q[i]·K[j] / sqrt(d)
        float max_val = -INFINITY;
        for (int j = 0; j < N; j++) {
            float score = 0.0f;
            for (int k = 0; k < d; k++) {
                score += Q[i * d + k] * K[j * d + k];
            }
            score *= scale;
            s_S[j] = score;
            if (score > max_val) max_val = score;
        }

        // Softmax: P[i][j] = exp(S[i][j] - max) / sum
        float sum_exp = 0.0f;
        for (int j = 0; j < N; j++) {
            s_S[j] = expf(s_S[j] - max_val);
            sum_exp += s_S[j];
        }

        // O[i][k] = sum_j P[i][j] * V[j][k]
        for (int k = 0; k < d; k++) {
            float out = 0.0f;
            for (int j = 0; j < N; j++) {
                out += (s_S[j] / sum_exp) * V[j * d + k];
            }
            O[i * d + k] = out;
        }
    }
}

int main() {
    int N = 16, d = 64;

    size_t bytes_q = N * d * sizeof(float);
    size_t bytes_k = N * d * sizeof(float);
    size_t bytes_v = N * d * sizeof(float);
    size_t bytes_o = N * d * sizeof(float);

    float *h_Q = new float[N * d];
    float *h_K = new float[N * d];
    float *h_V = new float[N * d];
    float *h_O = new float[N * d];

    for (int i = 0; i < N * d; i++) {
        h_Q[i] = (float)(rand() % 100) / 10.0f;
        h_K[i] = (float)(rand() % 100) / 10.0f;
        h_V[i] = (float)(rand() % 100) / 10.0f;
    }

    float *d_Q, *d_K, *d_V, *d_O;
    CUDA_CHECK(cudaMalloc(&d_Q, bytes_q));
    CUDA_CHECK(cudaMalloc(&d_K, bytes_k));
    CUDA_CHECK(cudaMalloc(&d_V, bytes_v));
    CUDA_CHECK(cudaMalloc(&d_O, bytes_o));

    CUDA_CHECK(cudaMemcpy(d_Q, h_Q, bytes_q, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K, h_K, bytes_k, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V, h_V, bytes_v, cudaMemcpyHostToDevice));

    printf("=== Standard Attention Baseline ===\n");
    printf("seq_len=%d, head_dim=%d\n", N, d);

    size_t shared_bytes = N * sizeof(float);
    dim3 block(1);
    dim3 grid(N);

    GpuTimer timer;

    // Warmup
    attention_baseline<<<grid, block, shared_bytes>>>(d_Q, d_K, d_V, d_O, N, d);
    CUDA_CHECK(cudaDeviceSynchronize());

    timer.start();
    attention_baseline<<<grid, block, shared_bytes>>>(d_Q, d_K, d_V, d_O, N, d);
    timer.stop();
    timer.sync();
    float t = timer.elapsed_millis();
    printf("Time: %.3f ms\n", t);

    // Verify
    CUDA_CHECK(cudaMemcpy(h_O, d_O, bytes_o, cudaMemcpyDeviceToHost));
    float checksum = 0.0f;
    for (int i = 0; i < N * d; i++) checksum += h_O[i] * h_O[i];
    printf("Output checksum: %f (no NaN/inf check)\n", checksum);

    printf("\nFlashAttention fuses the attention computation to avoid large\n");
    printf("intermediate matrices. See the FlashAttention papers for the tiling\n");
    printf("strategy that operates on blocks of Q, K, V in fast on-chip memory.\n");

    printf("\n--- FlashAttention tiling sketch (not compiled) ---\n");
    printf("/*\n");
    printf("// Tiled flash attention: process Q, K, V in blocks on fast SRAM\n");
    printf("// M = block count along seq_len, brick_size = tile size\n");
    printf("//\n");
    printf("// for each Q_block in ceil(N / brick_size):\n");
    printf("//   load Q_block from HBM to SRAM\n");
    printf("//   initialize O_block = 0, m = -inf, l = 0  (online softmax state)\n");
    printf("//\n");
    printf("//   for each K_block in ceil(N / brick_size):\n");
    printf("//     load K_block, V_block from HBM to SRAM\n");
    printf("//     S_block = Q_block * K_block^T   (on SRAM)\n");
    printf("//     m_new = max(m, rowmax(S_block))\n");
    printf("//     P_block = exp(S_block - m_new)\n");
    printf("//     l = l * exp(m - m_new) + rowsum(P_block)\n");
    printf("//     O_block = O_block * exp(m - m_new) + P_block * V_block\n");
    printf("//     m = m_new\n");
    printf("//\n");
    printf("//   O_block = O_block / l   (rescale by online softmax)\n");
    printf("//   write O_block from SRAM to HBM\n");
    printf("*/\n");

    CUDA_CHECK(cudaFree(d_Q));
    CUDA_CHECK(cudaFree(d_K));
    CUDA_CHECK(cudaFree(d_V));
    CUDA_CHECK(cudaFree(d_O));
    delete[] h_Q;
    delete[] h_K;
    delete[] h_V;
    delete[] h_O;

    return 0;
}
