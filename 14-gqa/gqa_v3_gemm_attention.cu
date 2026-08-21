// Grouped-query attention implemented as two v3 register-tiled GEMMs per
// query head, with a materialized score/probability matrix between them.
//
// Q: [B, Hq, S, D], K/V: [B, Hkv, S, D], O: [B, Hq, S, D].

#include "helpers.h"
#include "timing.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

constexpr int BX = 16, BY = 16, TM = 4, BK = 16;

template <bool TransposeB>
__global__ void gemm_v3(const float* A, const float* B, float* C, int M, int N,
                        int K) {
  __shared__ float As[BY * TM][BK];
  __shared__ float Bs[BK][BX];
  const int block_row = blockIdx.y * BY * TM;
  const int col = blockIdx.x * BX + threadIdx.x;
  float acc[TM] = {};

  for (int kt = 0; kt < K; kt += BK) {
#pragma unroll
    for (int i = 0; i < TM; ++i) {
      const int local_row = threadIdx.y + i * BY;
      const int row = block_row + local_row;
      As[local_row][threadIdx.x] =
          row < M && kt + threadIdx.x < K
              ? A[size_t(row) * K + kt + threadIdx.x]
              : 0.0f;
    }
    const int k = kt + threadIdx.y;
    if (k < K && col < N) {
      // Normal B is [K,N]. Transposed-B mode consumes an underlying [N,K]
      // matrix directly, which is exactly the storage layout of a K head.
      Bs[threadIdx.y][threadIdx.x] =
          TransposeB ? B[size_t(col) * K + k] : B[size_t(k) * N + col];
    } else {
      Bs[threadIdx.y][threadIdx.x] = 0.0f;
    }
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      const float b = Bs[kk][threadIdx.x];
#pragma unroll
      for (int i = 0; i < TM; ++i)
        acc[i] = fmaf(As[threadIdx.y + i * BY][kk], b, acc[i]);
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = block_row + threadIdx.y + i * BY;
    if (row < M && col < N) C[size_t(row) * N + col] = acc[i];
  }
}

__global__ void softmax_rows(float* scores, int sequence, float scale,
                             bool causal) {
  const int row = blockIdx.x;
  extern __shared__ float reduction[];
  float local_max = -INFINITY;
  const int limit = causal ? row + 1 : sequence;
  for (int col = threadIdx.x; col < limit; col += blockDim.x)
    local_max = fmaxf(local_max, scores[size_t(row) * sequence + col] * scale);
  reduction[threadIdx.x] = local_max;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride; stride >>= 1) {
    if (threadIdx.x < stride)
      reduction[threadIdx.x] =
          fmaxf(reduction[threadIdx.x], reduction[threadIdx.x + stride]);
    __syncthreads();
  }
  const float maximum = reduction[0];
  float local_sum = 0.0f;
  for (int col = threadIdx.x; col < limit; col += blockDim.x) {
    const float probability =
        expf(scores[size_t(row) * sequence + col] * scale - maximum);
    scores[size_t(row) * sequence + col] = probability;
    local_sum += probability;
  }
  for (int col = limit + threadIdx.x; col < sequence; col += blockDim.x)
    scores[size_t(row) * sequence + col] = 0.0f;
  reduction[threadIdx.x] = local_sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride; stride >>= 1) {
    if (threadIdx.x < stride)
      reduction[threadIdx.x] += reduction[threadIdx.x + stride];
    __syncthreads();
  }
  const float inverse_sum = 1.0f / reduction[0];
  for (int col = threadIdx.x; col < limit; col += blockDim.x)
    scores[size_t(row) * sequence + col] *= inverse_sum;
}

static void launch_gemm(const float* A, const float* B, float* C, int M,
                        int N, int K, bool transpose_b) {
  const dim3 grid((N + BX - 1) / BX, (M + BY * TM - 1) / (BY * TM));
  const dim3 block(BX, BY);
  if (transpose_b)
    gemm_v3<true><<<grid, block>>>(A, B, C, M, N, K);
  else
    gemm_v3<false><<<grid, block>>>(A, B, C, M, N, K);
}

// workspace must contain B * Hq * S * S floats. Keeping every head's
// probabilities makes this API stream-safe; a production implementation would
// fuse softmax/second GEMM or reuse smaller workspace with explicit ordering.
void gqa(const float* q, const float* k, const float* v, float* o,
         float* workspace, int batch, int query_heads, int kv_heads,
         int sequence, int head_dim, bool causal) {
  const int group_size = query_heads / kv_heads;
  const size_t q_head_stride = size_t(sequence) * head_dim;
  const size_t kv_head_stride = size_t(sequence) * head_dim;
  const size_t score_stride = size_t(sequence) * sequence;
  const float scale = 1.0f / std::sqrt(float(head_dim));

  for (int b = 0; b < batch; ++b) {
    for (int qh = 0; qh < query_heads; ++qh) {
      const int kvh = qh / group_size;
      const size_t q_head = (size_t(b) * query_heads + qh) * q_head_stride;
      const size_t kv_head = (size_t(b) * kv_heads + kvh) * kv_head_stride;
      const size_t score_head =
          (size_t(b) * query_heads + qh) * score_stride;

      launch_gemm(q + q_head, k + kv_head, workspace + score_head, sequence,
                  sequence, head_dim, true);                // Q K^T
      softmax_rows<<<sequence, 256, 256 * sizeof(float)>>>(
          workspace + score_head, sequence, scale, causal); // softmax
      launch_gemm(workspace + score_head, v + kv_head, o + q_head, sequence,
                  head_dim, sequence, false);               // P V
    }
  }
}

static void reference(const std::vector<float>& q, const std::vector<float>& k,
                      const std::vector<float>& v, std::vector<float>& out,
                      int batch, int hq, int hkv, int s, int d, bool causal) {
  std::vector<double> scores(s);
  const int group = hq / hkv;
  for (int b = 0; b < batch; ++b)
    for (int qh = 0; qh < hq; ++qh) {
      const int kvh = qh / group;
      const size_t qb = (size_t(b) * hq + qh) * s * d;
      const size_t kb = (size_t(b) * hkv + kvh) * s * d;
      for (int qi = 0; qi < s; ++qi) {
        const int limit = causal ? qi + 1 : s;
        double maximum = -INFINITY;
        for (int kj = 0; kj < limit; ++kj) {
          double dot = 0.0;
          for (int x = 0; x < d; ++x)
            dot += double(q[qb + size_t(qi) * d + x]) *
                   k[kb + size_t(kj) * d + x];
          scores[kj] = dot / std::sqrt(double(d));
          maximum = std::max(maximum, scores[kj]);
        }
        double sum = 0.0;
        for (int kj = 0; kj < limit; ++kj)
          sum += scores[kj] = std::exp(scores[kj] - maximum);
        for (int x = 0; x < d; ++x) {
          double value = 0.0;
          for (int kj = 0; kj < limit; ++kj)
            value += scores[kj] * v[kb + size_t(kj) * d + x];
          out[qb + size_t(qi) * d + x] = float(value / sum);
        }
      }
    }
}

int main(int argc, char** argv) {
  int batch = 1, hq = 8, hkv = 2, s = 128, d = 64, causal = 1;
  if (argc != 1 && argc != 7) {
    std::fprintf(stderr, "Usage: %s [B Hq Hkv S D causal:0|1]\n", argv[0]);
    return EXIT_FAILURE;
  }
  if (argc == 7) {
    batch = std::atoi(argv[1]); hq = std::atoi(argv[2]);
    hkv = std::atoi(argv[3]); s = std::atoi(argv[4]);
    d = std::atoi(argv[5]); causal = std::atoi(argv[6]);
  }
  if (batch <= 0 || hq <= 0 || hkv <= 0 || s <= 0 || d <= 0 ||
      hq % hkv || (causal != 0 && causal != 1)) {
    std::fprintf(stderr, "Require positive sizes, Hq %% Hkv == 0, causal 0/1.\n");
    return EXIT_FAILURE;
  }
  const size_t qe = size_t(batch) * hq * s * d;
  const size_t ke = size_t(batch) * hkv * s * d;
  const size_t we = size_t(batch) * hq * s * s;
  std::vector<float> hqv(qe), hkvv(ke), hv(ke), hout(qe), href(qe);
  std::mt19937 rng(1234);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  for (float& x : hqv) x = dist(rng);
  for (float& x : hkvv) x = dist(rng);
  for (float& x : hv) x = dist(rng);
  float *dq, *dk, *dv, *doo, *dw;
  CUDA_CHECK(cudaMalloc(&dq, qe * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dk, ke * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dv, ke * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&doo, qe * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dw, we * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(dq, hqv.data(), qe * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dk, hkvv.data(), ke * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dv, hv.data(), ke * sizeof(float), cudaMemcpyHostToDevice));
  GpuTimer timer; timer.start();
  gqa(dq, dk, dv, doo, dw, batch, hq, hkv, s, d, causal != 0);
  timer.stop(); timer.sync(); CUDA_CHECK_LAST();
  CUDA_CHECK(cudaMemcpy(hout.data(), doo, qe * sizeof(float), cudaMemcpyDeviceToHost));
  reference(hqv, hkvv, hv, href, batch, hq, hkv, s, d, causal != 0);
  double max_abs = 0.0, max_rel = 0.0;
  for (size_t i = 0; i < qe; ++i) {
    const double error = std::fabs(double(hout[i]) - href[i]);
    max_abs = std::max(max_abs, error);
    max_rel = std::max(max_rel, error / (std::fabs(href[i]) + 1e-6));
  }
  std::printf("v3 GEMM GQA: B=%d Hq=%d Hkv=%d S=%d D=%d causal=%d\n",
              batch, hq, hkv, s, d, causal);
  std::printf("Time: %.3f ms, workspace: %.2f MiB, verification: %s "
              "(max abs %.3e, max rel %.3e)\n", timer.elapsed_millis(),
              we * sizeof(float) / (1024.0 * 1024.0),
              max_abs < 3e-4 ? "PASSED" : "FAILED", max_abs, max_rel);
  CUDA_CHECK(cudaFree(dq)); CUDA_CHECK(cudaFree(dk)); CUDA_CHECK(cudaFree(dv));
  CUDA_CHECK(cudaFree(doo)); CUDA_CHECK(cudaFree(dw));
  return max_abs < 3e-4 ? EXIT_SUCCESS : EXIT_FAILURE;
}
