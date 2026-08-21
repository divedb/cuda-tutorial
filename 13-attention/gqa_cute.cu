/*
 * Grouped-query attention using CuTe tensor/layout abstractions.
 *
 * Q/O: [batch, query_heads, sequence, head_dim] (BHSD)
 * K/V: [batch, kv_heads,    sequence, head_dim] (BHSD)
 *
 * One block computes one output row. K/V are streamed through CuTe shared-
 * memory tensors in sequence tiles, and online softmax avoids an S x S matrix.
 * This is an instructional FP32 CUDA-core kernel, not a FlashAttention-level
 * tensor-core implementation.
 */

#include "helpers.h"
#include "timing.h"

#include <cute/tensor.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace cute;

constexpr int kThreads = 128;
constexpr int kSequenceTile = 32;
constexpr int kMaxHeadDim = 128;

__global__ void gqa_cute_forward(const float* __restrict__ q,
                                 const float* __restrict__ k,
                                 const float* __restrict__ v,
                                 float* __restrict__ output, int batch_size,
                                 int query_heads, int kv_heads, int sequence,
                                 int head_dim, bool causal) {
  const int query_pos = blockIdx.x;
  const int query_head = blockIdx.y;
  const int batch = blockIdx.z;
  const int tid = threadIdx.x;
  if (batch >= batch_size) return;

  // CuTe views make the logical tensor coordinates explicit while preserving
  // the contiguous BHSD storage used by the raw CUDA and CPU references.
  auto q_layout = make_layout(
      make_shape(batch_size, query_heads, sequence, head_dim),
      make_stride(query_heads * sequence * head_dim, sequence * head_dim,
                  head_dim, Int<1>{}));
  auto kv_layout = make_layout(
      make_shape(batch_size, kv_heads, sequence, head_dim),
      make_stride(kv_heads * sequence * head_dim, sequence * head_dim,
                  head_dim, Int<1>{}));
  Tensor gQ = make_tensor(make_gmem_ptr(q), q_layout);
  Tensor gK = make_tensor(make_gmem_ptr(k), kv_layout);
  Tensor gV = make_tensor(make_gmem_ptr(v), kv_layout);
  Tensor gO = make_tensor(make_gmem_ptr(output), q_layout);

  extern __shared__ float shared_storage[];
  auto tile_layout = make_layout(
      make_shape(Int<kSequenceTile>{}, head_dim),
      make_stride(head_dim, Int<1>{}));
  Tensor sK = make_tensor(make_smem_ptr(shared_storage), tile_layout);
  Tensor sV = make_tensor(
      make_smem_ptr(shared_storage + kSequenceTile * head_dim), tile_layout);
  __shared__ float reduction[kThreads];
  __shared__ float old_output_scale;
  __shared__ float current_value_weight;
  __shared__ float final_row_sum;

  const int kv_head = query_head / (query_heads / kv_heads);
  const int key_limit = causal ? query_pos + 1 : sequence;
  const float qk_scale = rsqrtf(float(head_dim));
  float accumulator = 0.0f;  // tid owns output dimension tid when tid < D.
  float row_max = -INFINITY;
  float row_sum = 0.0f;

  for (int tile_start = 0; tile_start < key_limit;
       tile_start += kSequenceTile) {
    const int valid_rows = min(kSequenceTile, key_limit - tile_start);
    const int tile_elements = valid_rows * head_dim;

    // Cooperative, coalesced global-to-shared copy through CuTe coordinates.
    for (int linear = tid; linear < tile_elements; linear += blockDim.x) {
      const int row = linear / head_dim;
      const int d = linear - row * head_dim;
      sK(row, d) = gK(batch, kv_head, tile_start + row, d);
      sV(row, d) = gV(batch, kv_head, tile_start + row, d);
    }
    __syncthreads();

    for (int row = 0; row < valid_rows; ++row) {
      float partial_dot = 0.0f;
      if (tid < head_dim)
        partial_dot = gQ(batch, query_head, query_pos, tid) * sK(row, tid);
      reduction[tid] = partial_dot;
      __syncthreads();
      for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) reduction[tid] += reduction[tid + stride];
        __syncthreads();
      }

      if (tid == 0) {
        const float score = reduction[0] * qk_scale;
        const float new_max = fmaxf(row_max, score);
        const float old_scale =
            row_sum == 0.0f ? 0.0f : expf(row_max - new_max);
        const float weight = expf(score - new_max);
        row_sum = row_sum * old_scale + weight;
        row_max = new_max;
        old_output_scale = old_scale;
        current_value_weight = weight;
        final_row_sum = row_sum;
      }
      __syncthreads();
      if (tid < head_dim)
        accumulator = accumulator * old_output_scale +
                      current_value_weight * sV(row, tid);
      __syncthreads();
    }
    __syncthreads();
  }

  if (tid < head_dim)
    gO(batch, query_head, query_pos, tid) = accumulator / final_row_sum;
}

static void reference_gqa(const std::vector<float>& q,
                          const std::vector<float>& k,
                          const std::vector<float>& v,
                          std::vector<float>& output, int batch_size,
                          int query_heads, int kv_heads, int sequence,
                          int head_dim, bool causal) {
  const int group_size = query_heads / kv_heads;
  const float scale = 1.0f / std::sqrt(float(head_dim));
  std::vector<double> scores(sequence);
  for (int b = 0; b < batch_size; ++b)
    for (int qh = 0; qh < query_heads; ++qh) {
      const int kvh = qh / group_size;
      for (int qi = 0; qi < sequence; ++qi) {
        const size_t q_base =
            ((size_t(b) * query_heads + qh) * sequence + qi) * head_dim;
        const size_t kv_head_base =
            (size_t(b) * kv_heads + kvh) * sequence * head_dim;
        const int limit = causal ? qi + 1 : sequence;
        double maximum = -INFINITY;
        for (int kj = 0; kj < limit; ++kj) {
          double dot = 0.0;
          const size_t kv_base = kv_head_base + size_t(kj) * head_dim;
          for (int d = 0; d < head_dim; ++d)
            dot += double(q[q_base + d]) * k[kv_base + d];
          scores[kj] = dot * scale;
          maximum = std::max(maximum, scores[kj]);
        }
        double denominator = 0.0;
        for (int kj = 0; kj < limit; ++kj) {
          scores[kj] = std::exp(scores[kj] - maximum);
          denominator += scores[kj];
        }
        for (int d = 0; d < head_dim; ++d) {
          double result = 0.0;
          for (int kj = 0; kj < limit; ++kj)
            result += scores[kj] *
                      v[kv_head_base + size_t(kj) * head_dim + d];
          output[q_base + d] = float(result / denominator);
        }
      }
    }
}

static int parse_positive(const char* text, const char* name) {
  char* end = nullptr;
  const long value = std::strtol(text, &end, 10);
  if (*text == '\0' || *end != '\0' || value <= 0 || value > 1000000) {
    std::fprintf(stderr, "Invalid %s: %s\n", name, text);
    std::exit(EXIT_FAILURE);
  }
  return int(value);
}

int main(int argc, char** argv) {
  int batch_size = 1, query_heads = 8, kv_heads = 2, sequence = 256;
  int head_dim = 64;
  bool causal = true;
  if (argc != 1 && argc != 6 && argc != 7) {
    std::fprintf(stderr,
                 "Usage: %s [batch query_heads kv_heads sequence head_dim "
                 "[causal:0|1]]\n",
                 argv[0]);
    return EXIT_FAILURE;
  }
  if (argc >= 6) {
    batch_size = parse_positive(argv[1], "batch");
    query_heads = parse_positive(argv[2], "query_heads");
    kv_heads = parse_positive(argv[3], "kv_heads");
    sequence = parse_positive(argv[4], "sequence");
    head_dim = parse_positive(argv[5], "head_dim");
  }
  if (argc == 7) {
    if ((argv[6][0] != '0' && argv[6][0] != '1') || argv[6][1] != '\0') {
      std::fprintf(stderr, "causal must be 0 or 1\n");
      return EXIT_FAILURE;
    }
    causal = argv[6][0] == '1';
  }
  if (query_heads % kv_heads != 0 || head_dim > kMaxHeadDim) {
    std::fprintf(stderr,
                 "query_heads must divide evenly by kv_heads and head_dim must "
                 "be <= %d\n",
                 kMaxHeadDim);
    return EXIT_FAILURE;
  }

  const size_t q_elements =
      size_t(batch_size) * query_heads * sequence * head_dim;
  const size_t kv_elements =
      size_t(batch_size) * kv_heads * sequence * head_dim;
  std::vector<float> h_q(q_elements), h_k(kv_elements), h_v(kv_elements);
  std::vector<float> h_output(q_elements), h_reference(q_elements);
  std::mt19937 generator(1234);
  std::uniform_real_distribution<float> distribution(-0.5f, 0.5f);
  for (float& x : h_q) x = distribution(generator);
  for (float& x : h_k) x = distribution(generator);
  for (float& x : h_v) x = distribution(generator);

  float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_output = nullptr;
  CUDA_CHECK(cudaMalloc(&d_q, q_elements * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_k, kv_elements * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_v, kv_elements * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_output, q_elements * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_elements * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), kv_elements * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), kv_elements * sizeof(float),
                        cudaMemcpyHostToDevice));

  const dim3 grid(sequence, query_heads, batch_size);
  const size_t shared_bytes =
      2 * kSequenceTile * head_dim * sizeof(float);
  gqa_cute_forward<<<grid, kThreads, shared_bytes>>>(
      d_q, d_k, d_v, d_output, batch_size, query_heads, kv_heads, sequence,
      head_dim, causal);
  CUDA_CHECK_LAST();
  CUDA_CHECK(cudaDeviceSynchronize());

  constexpr int kIterations = 20;
  GpuTimer timer;
  timer.start();
  for (int i = 0; i < kIterations; ++i)
    gqa_cute_forward<<<grid, kThreads, shared_bytes>>>(
        d_q, d_k, d_v, d_output, batch_size, query_heads, kv_heads, sequence,
        head_dim, causal);
  timer.stop();
  timer.sync();
  CUDA_CHECK_LAST();

  CUDA_CHECK(cudaMemcpy(h_output.data(), d_output, q_elements * sizeof(float),
                        cudaMemcpyDeviceToHost));
  reference_gqa(h_q, h_k, h_v, h_reference, batch_size, query_heads, kv_heads,
                sequence, head_dim, causal);
  double max_abs = 0.0;
  for (size_t i = 0; i < q_elements; ++i)
    max_abs = std::max(
        max_abs, std::abs(double(h_output[i]) - double(h_reference[i])));
  const bool passed = max_abs < 2e-4;

  std::printf("=== CuTe grouped-query attention ===\n");
  std::printf("B=%d Hq=%d Hkv=%d S=%d D=%d causal=%s group_size=%d\n",
              batch_size, query_heads, kv_heads, sequence, head_dim,
              causal ? "yes" : "no", query_heads / kv_heads);
  std::printf("Average kernel time: %.3f ms\n",
              timer.elapsed_millis() / kIterations);
  std::printf("Validation: %s (max abs %.3e)\n",
              passed ? "PASS" : "FAIL", max_abs);

  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_k));
  CUDA_CHECK(cudaFree(d_v));
  CUDA_CHECK(cudaFree(d_output));
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
