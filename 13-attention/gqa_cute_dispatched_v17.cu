/*
 * Grouped-query attention via cute_dispatch::SinglePrefillWithKVCacheDispatchedV17.
 *
 * Same CLI and validation harness as gqa_cute_dispatched.cu, but uses the
 * cp.async-pipelined v17 kernel defined in cute_single_prefill_v17.cuh.
 */

#include "cute_single_prefill_v17.cuh"
#include "helpers.h"
#include "timing.h"

#include <cuda_fp16.h>
#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/variants.cuh>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

constexpr uint32_t kHeadDim = 128;

using AttentionParams = flashinfer::SinglePrefillParams<half, half, half>;
using AttentionVariant = flashinfer::DefaultAttention<
    /*use_custom_mask=*/false, /*use_sliding_window=*/false,
    /*use_logits_soft_cap=*/false, /*use_alibi=*/false>;

template <flashinfer::MaskMode kMaskMode>
static cudaError_t launch_cute_v17(AttentionParams params,
                                  cudaStream_t stream = nullptr) {
  return cute_dispatch::SinglePrefillWithKVCacheDispatchedV17<
      kHeadDim, kHeadDim, flashinfer::PosEncodingMode::kRoPELlama,
      /*USE_FP16_QK_REDUCTION=*/false, kMaskMode, AttentionVariant>(
      params, /*tmp=*/nullptr, stream);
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

// Validate selected output rows in FP32 without constructing an S x S matrix.
static double validate_samples(const std::vector<half>& q,
                               const std::vector<half>& k,
                               const std::vector<half>& v,
                               const std::vector<half>& output, int sequence,
                               int query_heads, int kv_heads, bool causal) {
  const int group_size = query_heads / kv_heads;
  const float scale = 1.0f / std::sqrt(float(kHeadDim));
  double max_abs_error = 0.0;

  constexpr int kRowSamples = 8;
  constexpr int kHeadSamples = 4;
  for (int row_sample = 0; row_sample < kRowSamples; ++row_sample) {
    const int query_pos =
        row_sample * (sequence - 1) / std::max(kRowSamples - 1, 1);
    for (int head_sample = 0; head_sample < kHeadSamples; ++head_sample) {
      const int query_head =
          head_sample * (query_heads - 1) / std::max(kHeadSamples - 1, 1);
      const int kv_head = query_head / group_size;
      const size_t q_base =
          (size_t(query_pos) * query_heads + query_head) * kHeadDim;

      const int key_hi = causal ? query_pos : (sequence - 1);
      std::vector<float> scores(key_hi + 1);
      float maximum = -INFINITY;
      for (int key_pos = 0; key_pos <= key_hi; ++key_pos) {
        const size_t kv_base =
            (size_t(key_pos) * kv_heads + kv_head) * kHeadDim;
        float dot = 0.0f;
        for (uint32_t d = 0; d < kHeadDim / 2; ++d) {
          const float freq = std::pow(1.0f / 10000.0f,
                                      float(2 * d) / float(kHeadDim));
          const float qa = float(query_pos) * freq;
          const float ka = float(key_pos) * freq;
          const float qc = std::cos(qa), qs = std::sin(qa);
          const float kc = std::cos(ka), ks = std::sin(ka);
          const float q0 = __half2float(q[q_base + d]);
          const float q1 = __half2float(q[q_base + d + kHeadDim / 2]);
          const float k0 = __half2float(k[kv_base + d]);
          const float k1 = __half2float(k[kv_base + d + kHeadDim / 2]);
          dot += (q0 * qc - q1 * qs) * (k0 * kc - k1 * ks) +
                 (q1 * qc + q0 * qs) * (k1 * kc + k0 * ks);
        }
        scores[key_pos] = dot * scale;
        maximum = std::max(maximum, scores[key_pos]);
      }
      float denominator = 0.0f;
      for (float& score : scores) {
        score = std::exp(score - maximum);
        denominator += score;
      }
      for (uint32_t d = 0; d < kHeadDim; ++d) {
        float expected = 0.0f;
        for (int key_pos = 0; key_pos <= key_hi; ++key_pos) {
          const size_t v_index =
              (size_t(key_pos) * kv_heads + kv_head) * kHeadDim + d;
          expected += scores[key_pos] * __half2float(v[v_index]);
        }
        expected /= denominator;
        max_abs_error = std::max(
            max_abs_error,
            std::abs(double(expected) - __half2float(output[q_base + d])));
      }
    }
  }
  return max_abs_error;
}

int main(int argc, char** argv) {
  int sequence = 1024, query_heads = 32, kv_heads = 8;
  bool causal = true;
  if (argc != 1 && argc != 4 && argc != 5) {
    std::fprintf(stderr, "Usage: %s [sequence query_heads kv_heads [causal]]\n",
                 argv[0]);
    return EXIT_FAILURE;
  }
  if (argc >= 4) {
    sequence = parse_positive(argv[1], "sequence");
    query_heads = parse_positive(argv[2], "query_heads");
    kv_heads = parse_positive(argv[3], "kv_heads");
  }
  if (argc == 5) {
    const long c = std::strtol(argv[4], nullptr, 10);
    causal = (c != 0);
  }
  if (query_heads % kv_heads != 0) {
    std::fprintf(stderr, "query_heads must be divisible by kv_heads\n");
    return EXIT_FAILURE;
  }

  const size_t q_elements = size_t(sequence) * query_heads * kHeadDim;
  const size_t kv_elements = size_t(sequence) * kv_heads * kHeadDim;
  std::vector<half> h_q(q_elements), h_k(kv_elements), h_v(kv_elements);
  std::vector<half> h_output(q_elements);
  std::mt19937 generator(1234);
  std::uniform_real_distribution<float> distribution(-0.5f, 0.5f);
  for (half& x : h_q) x = __float2half(distribution(generator));
  for (half& x : h_k) x = __float2half(distribution(generator));
  for (half& x : h_v) x = __float2half(distribution(generator));

  half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_output = nullptr;
  CUDA_CHECK(cudaMalloc(&d_q, q_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_k, kv_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_v, kv_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_output, q_elements * sizeof(half)));
  CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_elements * sizeof(half),
                         cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), kv_elements * sizeof(half),
                         cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), kv_elements * sizeof(half),
                         cudaMemcpyHostToDevice));

  AttentionParams params(
      d_q, d_k, d_v, /*custom_mask=*/nullptr, d_output, /*lse=*/nullptr,
      /*alibi_slopes=*/nullptr, query_heads, kv_heads, sequence, sequence,
      query_heads * kHeadDim, kHeadDim, kv_heads * kHeadDim, kHeadDim,
      kHeadDim, /*window_left=*/-1, /*logits_soft_cap=*/0.0f,
      /*sm_scale=*/1.0f / std::sqrt(float(kHeadDim)), /*rope_scale=*/1.0f,
      /*rope_theta=*/10000.0f);

  cudaError_t status = causal
      ? launch_cute_v17<flashinfer::MaskMode::kCausal>(params)
      : launch_cute_v17<flashinfer::MaskMode::kNone>(params);
  if (status != cudaSuccess) {
    std::fprintf(stderr, "kernel launch failed: %s\n",
                 cudaGetErrorString(status));
    return EXIT_FAILURE;
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  constexpr int kWarmup = 10;
  constexpr int kIterations = 100;
  auto launch = [&]() {
    return causal
        ? launch_cute_v17<flashinfer::MaskMode::kCausal>(params)
        : launch_cute_v17<flashinfer::MaskMode::kNone>(params);
  };
  for (int i = 0; i < kWarmup; ++i) CUDA_CHECK(launch());
  CUDA_CHECK(cudaDeviceSynchronize());

  GpuTimer timer;
  timer.start();
  for (int i = 0; i < kIterations; ++i) CUDA_CHECK(launch());
  timer.stop();
  timer.sync();

  CUDA_CHECK(cudaMemcpy(h_output.data(), d_output, q_elements * sizeof(half),
                         cudaMemcpyDeviceToHost));
  const double max_abs = validate_samples(h_q, h_k, h_v, h_output, sequence,
                                          query_heads, kv_heads, causal);
  const bool passed = max_abs < 2e-2;
  const double mha_kv_mib =
      2.0 * sequence * query_heads * kHeadDim * sizeof(half) / (1024.0 * 1024.0);
  const double gqa_kv_mib =
      2.0 * sequence * kv_heads * kHeadDim * sizeof(half) / (1024.0 * 1024.0);

  std::printf("=== CuTe v17 fused RoPE GQA attention ===\n");
  std::printf("S=%d Hq=%d Hkv=%d D=%u causal=%s FP16 (group size=%d)\n", sequence,
              query_heads, kv_heads, kHeadDim, causal ? "yes" : "no",
              query_heads / kv_heads);
  std::printf("Average kernel time: %.3f ms (%d iterations)\n",
              timer.elapsed_millis() / kIterations, kIterations);
  std::printf("K/V storage: %.2f MiB vs %.2f MiB for MHA (%.1fx smaller)\n",
              gqa_kv_mib, mha_kv_mib, mha_kv_mib / gqa_kv_mib);
  std::printf("Sampled validation: %s (max abs %.3e)\n",
              passed ? "PASS" : "FAIL", max_abs);

  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_k));
  CUDA_CHECK(cudaFree(d_v));
  CUDA_CHECK(cudaFree(d_output));
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
