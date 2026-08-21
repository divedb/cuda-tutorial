/*
 * Grouped-query attention (GQA), raw CUDA forward pass.
 *
 * Q: [batch, query_heads, sequence, head_dim]
 * K/V: [batch, kv_heads, sequence, head_dim]
 * O: [batch, query_heads, sequence, head_dim]
 *
 * Query heads are split evenly among the fewer K/V heads.  For example,
 * q_heads=8 and kv_heads=2 maps query heads 0..3 to K/V head 0 and 4..7
 * to K/V head 1.  MHA is the special case q_heads == kv_heads; MQA is the
 * special case kv_heads == 1.
 *
 * The kernel assigns one block to one output row.  Threads cooperate on each
 * Q.K dot product and keep different output dimensions in registers.  Online
 * softmax makes the operation numerically stable without materializing the
 * O(sequence^2) score/probability matrix.
 */

#include "helpers.h"
#include "timing.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

constexpr int kThreads = 128;
constexpr int kMaxHeadDim = 256;

__global__ void grouped_query_attention_forward(
    const float *__restrict__ q, const float *__restrict__ k,
    const float *__restrict__ v, float *__restrict__ out, int query_heads,
    int kv_heads, int sequence, int head_dim, bool causal) {
  const int query_pos = blockIdx.x;
  const int query_head = blockIdx.y;
  const int batch = blockIdx.z;
  const int tid = threadIdx.x;
  const int queries_per_kv = query_heads / kv_heads;
  const int kv_head = query_head / queries_per_kv;

  const size_t q_base =
      ((size_t(batch) * query_heads + query_head) * sequence + query_pos) *
      head_dim;
  const size_t kv_head_base =
      (size_t(batch) * kv_heads + kv_head) * sequence * head_dim;

  // One partial output per dimension owned by this thread.  The common
  // D<=128 case uses one accumulator and D=256 uses two.
  float accumulator[kMaxHeadDim / kThreads] = {0.0f, 0.0f};
  __shared__ float reduction[kThreads];
  __shared__ float softmax_scale;
  __shared__ float value_weight;

  float row_max = -INFINITY;
  float row_sum = 0.0f;
  const int key_limit = causal ? query_pos + 1 : sequence;
  const float scale = rsqrtf(float(head_dim));

  for (int key_pos = 0; key_pos < key_limit; ++key_pos) {
    const size_t kv_base = kv_head_base + size_t(key_pos) * head_dim;
    float partial_dot = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x)
      partial_dot += q[q_base + d] * k[kv_base + d];

    reduction[tid] = partial_dot;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (tid < stride)
        reduction[tid] += reduction[tid + stride];
      __syncthreads();
    }

    if (tid == 0) {
      const float score = reduction[0] * scale;
      const float new_max = fmaxf(row_max, score);
      const float old_scale = (row_sum == 0.0f) ? 0.0f : expf(row_max - new_max);
      const float weight = expf(score - new_max);
      row_sum = row_sum * old_scale + weight;
      row_max = new_max;
      softmax_scale = old_scale;
      value_weight = weight;
      reduction[0] = row_sum;
    }
    __syncthreads();

    // Keep output dimensions in registers while streaming K/V rows.
    for (int d = tid, slot = 0; d < head_dim; d += blockDim.x, ++slot)
      accumulator[slot] = accumulator[slot] * softmax_scale +
                          value_weight * v[kv_base + d];
    __syncthreads();
  }

  const float inverse_sum = 1.0f / reduction[0];
  for (int d = tid, slot = 0; d < head_dim; d += blockDim.x, ++slot)
    out[q_base + d] = accumulator[slot] * inverse_sum;
}

static void reference_gqa(const std::vector<float> &q,
                          const std::vector<float> &k,
                          const std::vector<float> &v,
                          std::vector<float> &out, int batch,
                          int query_heads, int kv_heads, int sequence,
                          int head_dim, bool causal) {
  const int queries_per_kv = query_heads / kv_heads;
  const double scale = 1.0 / std::sqrt(double(head_dim));
  std::vector<double> scores(sequence);

  for (int b = 0; b < batch; ++b) {
    for (int qh = 0; qh < query_heads; ++qh) {
      const int kvh = qh / queries_per_kv;
      for (int qi = 0; qi < sequence; ++qi) {
        const size_t q_base =
            ((size_t(b) * query_heads + qh) * sequence + qi) * head_dim;
        const size_t kv_head_base =
            (size_t(b) * kv_heads + kvh) * sequence * head_dim;
        const int key_limit = causal ? qi + 1 : sequence;
        double maximum = -INFINITY;
        for (int kj = 0; kj < key_limit; ++kj) {
          double dot = 0.0;
          const size_t kv_base = kv_head_base + size_t(kj) * head_dim;
          for (int d = 0; d < head_dim; ++d)
            dot += double(q[q_base + d]) * k[kv_base + d];
          scores[kj] = dot * scale;
          maximum = std::max(maximum, scores[kj]);
        }
        double denominator = 0.0;
        for (int kj = 0; kj < key_limit; ++kj) {
          scores[kj] = std::exp(scores[kj] - maximum);
          denominator += scores[kj];
        }
        for (int d = 0; d < head_dim; ++d) {
          double result = 0.0;
          for (int kj = 0; kj < key_limit; ++kj) {
            const size_t v_index =
                kv_head_base + size_t(kj) * head_dim + d;
            result += scores[kj] * double(v[v_index]);
          }
          out[q_base + d] = float(result / denominator);
        }
      }
    }
  }
}

static int parse_positive(const char *text, const char *name) {
  char *end = nullptr;
  const long value = std::strtol(text, &end, 10);
  if (*text == '\0' || *end != '\0' || value <= 0 || value > 1000000) {
    std::fprintf(stderr, "Invalid %s: %s\n", name, text);
    std::exit(EXIT_FAILURE);
  }
  return int(value);
}

int main(int argc, char **argv) {
  int batch = 2, query_heads = 8, kv_heads = 2, sequence = 128;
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
    batch = parse_positive(argv[1], "batch");
    query_heads = parse_positive(argv[2], "query_heads");
    kv_heads = parse_positive(argv[3], "kv_heads");
    sequence = parse_positive(argv[4], "sequence");
    head_dim = parse_positive(argv[5], "head_dim");
  }
  if (argc == 7) {
    const int value = std::atoi(argv[6]);
    if ((value != 0 && value != 1) || argv[6][1] != '\0') {
      std::fprintf(stderr, "causal must be 0 or 1\n");
      return EXIT_FAILURE;
    }
    causal = value != 0;
  }
  if (query_heads % kv_heads != 0) {
    std::fprintf(stderr, "query_heads must be divisible by kv_heads\n");
    return EXIT_FAILURE;
  }
  if (head_dim > kMaxHeadDim) {
    std::fprintf(stderr, "head_dim must be at most %d\n", kMaxHeadDim);
    return EXIT_FAILURE;
  }
  if (batch > 65535 || query_heads > 65535) {
    std::fprintf(stderr, "batch and head counts must fit CUDA grid limits\n");
    return EXIT_FAILURE;
  }

  const size_t q_elements =
      size_t(batch) * query_heads * sequence * head_dim;
  const size_t kv_elements =
      size_t(batch) * kv_heads * sequence * head_dim;
  std::vector<float> h_q(q_elements), h_k(kv_elements), h_v(kv_elements);
  std::vector<float> h_out(q_elements), h_reference(q_elements);
  std::mt19937 generator(1234);
  std::uniform_real_distribution<float> distribution(-0.5f, 0.5f);
  for (float &x : h_q) x = distribution(generator);
  for (float &x : h_k) x = distribution(generator);
  for (float &x : h_v) x = distribution(generator);

  float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_q, q_elements * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_k, kv_elements * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_v, kv_elements * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_out, q_elements * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_elements * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), kv_elements * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), kv_elements * sizeof(float),
                        cudaMemcpyHostToDevice));

  const dim3 grid(sequence, query_heads, batch);
  const dim3 block(kThreads);
  grouped_query_attention_forward<<<grid, block>>>(
      d_q, d_k, d_v, d_out, query_heads, kv_heads, sequence, head_dim, causal);
  CUDA_CHECK_LAST();
  CUDA_CHECK(cudaDeviceSynchronize());

  constexpr int kIterations = 20;
  GpuTimer timer;
  timer.start();
  for (int i = 0; i < kIterations; ++i)
    grouped_query_attention_forward<<<grid, block>>>(
        d_q, d_k, d_v, d_out, query_heads, kv_heads, sequence, head_dim, causal);
  timer.stop();
  timer.sync();
  CUDA_CHECK_LAST();

  CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, q_elements * sizeof(float),
                        cudaMemcpyDeviceToHost));
  reference_gqa(h_q, h_k, h_v, h_reference, batch, query_heads, kv_heads,
                sequence, head_dim, causal);

  double max_abs = 0.0, max_rel = 0.0;
  for (size_t i = 0; i < q_elements; ++i) {
    const double error = std::abs(double(h_out[i]) - h_reference[i]);
    max_abs = std::max(max_abs, error);
    max_rel = std::max(max_rel, error / (std::abs(h_reference[i]) + 1e-6));
  }
  const bool passed = max_abs < 2e-4;
  const double mha_kv_mib =
      2.0 * batch * query_heads * sequence * head_dim * sizeof(float) /
      (1024.0 * 1024.0);
  const double gqa_kv_mib =
      2.0 * batch * kv_heads * sequence * head_dim * sizeof(float) /
      (1024.0 * 1024.0);

  std::printf("=== Raw CUDA grouped-query attention ===\n");
  std::printf("B=%d Hq=%d Hkv=%d S=%d D=%d causal=%s (group size=%d)\n",
              batch, query_heads, kv_heads, sequence, head_dim,
              causal ? "yes" : "no", query_heads / kv_heads);
  std::printf("Average kernel time: %.3f ms (%d iterations)\n",
              timer.elapsed_millis() / kIterations, kIterations);
  std::printf("K/V storage: %.2f MiB vs %.2f MiB for MHA (%.1fx smaller)\n",
              gqa_kv_mib, mha_kv_mib, mha_kv_mib / gqa_kv_mib);
  std::printf("Validation: %s (max abs %.3e, max rel %.3e)\n",
              passed ? "PASS" : "FAIL", max_abs, max_rel);

  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_k));
  CUDA_CHECK(cudaFree(d_v));
  CUDA_CHECK(cudaFree(d_out));
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
