/*
 * Correctness + performance benchmark: CuTe v18 fused-RoPE prefill vs
 * FlashInfer's SinglePrefillWithKVCacheDispatched with
 * PosEncodingMode::kRoPELlama.
 *
 * Both kernels run on identical device buffers (separate outputs) and are
 * validated against a RoPE-aware FP32 CPU reference on sampled rows.
 * Timing interleaves the two implementations in blocks so slow thermal
 * drift affects both equally.
 *
 * Usage:
 *   gqa_cute_dispatched_v18                  # sweep a table of configs
 *   gqa_cute_dispatched_v18 S Hq Hkv [causal]  # single config
 */

#include "cute_single_prefill_v18.cuh"
#include "helpers.h"
#include "timing.h"

#include <cuda_fp16.h>
#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/prefill.cuh>
#include <flashinfer/attention/variants.cuh>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

constexpr uint32_t kHeadDim = 128;
constexpr float kRopeTheta = 10000.0f;
constexpr float kRopeScale = 1.0f;

using AttentionParams = flashinfer::SinglePrefillParams<half, half, half>;
using AttentionVariant = flashinfer::DefaultAttention<
    /*use_custom_mask=*/false, /*use_sliding_window=*/false,
    /*use_logits_soft_cap=*/false, /*use_alibi=*/false>;

template <flashinfer::MaskMode kMaskMode>
static cudaError_t launch_cute_v18(AttentionParams params,
                                   cudaStream_t stream = nullptr) {
  return cute_dispatch::SinglePrefillWithKVCacheDispatchedV18<
      kHeadDim, kHeadDim, flashinfer::PosEncodingMode::kRoPELlama,
      /*USE_FP16_QK_REDUCTION=*/false, kMaskMode, AttentionVariant>(
      params, /*tmp=*/nullptr, stream);
}

template <flashinfer::MaskMode kMaskMode>
static cudaError_t launch_flashinfer(AttentionParams params,
                                     cudaStream_t stream = nullptr) {
  return flashinfer::SinglePrefillWithKVCacheDispatched<
      kHeadDim, kHeadDim, flashinfer::PosEncodingMode::kRoPELlama,
      /*use_fp16_qk_reduction=*/false, kMaskMode, AttentionVariant>(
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

// Half-split (NeoX/Llama) RoPE rotation of one head vector at `pos`.
static void rotate_rope(std::vector<float>& v, int pos) {
  const int half = int(kHeadDim) / 2;
  for (int d = 0; d < half; ++d) {
    const float freq =
        (1.0f / kRopeScale) *
        std::pow(1.0f / kRopeTheta, float(2 * d) / float(kHeadDim));
    const float angle = float(pos) * freq;
    const float c = std::cos(angle), s = std::sin(angle);
    const float x = v[d], y = v[d + half];
    v[d] = x * c - y * s;
    v[d + half] = y * c + x * s;
  }
}

// Validate sampled output rows against a RoPE-aware FP32 reference.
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

      // Rotated query at the KV-aligned position (kv_len == qo_len here, so
      // the offset kv_len - qo_len is zero, but keep the general form).
      std::vector<float> q_rot(kHeadDim);
      for (uint32_t d = 0; d < kHeadDim; ++d)
        q_rot[d] = __half2float(q[q_base + d]);
      rotate_rope(q_rot, query_pos);

      const int key_hi = causal ? query_pos : (sequence - 1);
      std::vector<float> scores(key_hi + 1);
      float maximum = -INFINITY;
      std::vector<float> k_rot(kHeadDim);
      for (int key_pos = 0; key_pos <= key_hi; ++key_pos) {
        const size_t kv_base =
            (size_t(key_pos) * kv_heads + kv_head) * kHeadDim;
        for (uint32_t d = 0; d < kHeadDim; ++d)
          k_rot[d] = __half2float(k[kv_base + d]);
        rotate_rope(k_rot, key_pos);
        float dot = 0.0f;
        for (uint32_t d = 0; d < kHeadDim; ++d) dot += q_rot[d] * k_rot[d];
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

struct BenchResult {
  double v18_ms, fi_ms;
  double v18_err, fi_err;
  bool v18_pass, fi_pass;
};

static BenchResult run_config(int sequence, int query_heads, int kv_heads,
                              bool causal) {
  const size_t q_elements = size_t(sequence) * query_heads * kHeadDim;
  const size_t kv_elements = size_t(sequence) * kv_heads * kHeadDim;
  std::vector<half> h_q(q_elements), h_k(kv_elements), h_v(kv_elements);
  std::vector<half> h_o(q_elements);
  std::mt19937 generator(1234);
  std::uniform_real_distribution<float> distribution(-0.5f, 0.5f);
  for (half& x : h_q) x = __float2half(distribution(generator));
  for (half& x : h_k) x = __float2half(distribution(generator));
  for (half& x : h_v) x = __float2half(distribution(generator));

  half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
  half *d_o_v18 = nullptr, *d_o_fi = nullptr;
  CUDA_CHECK(cudaMalloc(&d_q, q_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_k, kv_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_v, kv_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_o_v18, q_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_o_fi, q_elements * sizeof(half)));
  CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_elements * sizeof(half),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), kv_elements * sizeof(half),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), kv_elements * sizeof(half),
                        cudaMemcpyHostToDevice));

  auto make_params = [&](half* d_o) {
    return AttentionParams(
        d_q, d_k, d_v, /*custom_mask=*/nullptr, d_o, /*lse=*/nullptr,
        /*alibi_slopes=*/nullptr, query_heads, kv_heads, sequence, sequence,
        query_heads * kHeadDim, kHeadDim, kv_heads * kHeadDim, kHeadDim,
        kHeadDim, /*window_left=*/-1, /*logits_soft_cap=*/0.0f,
        /*sm_scale=*/1.0f / std::sqrt(float(kHeadDim)), kRopeScale,
        kRopeTheta);
  };
  AttentionParams params_v18 = make_params(d_o_v18);
  AttentionParams params_fi = make_params(d_o_fi);

  auto launch_a = [&]() {
    return causal ? launch_cute_v18<flashinfer::MaskMode::kCausal>(params_v18)
                  : launch_cute_v18<flashinfer::MaskMode::kNone>(params_v18);
  };
  auto launch_b = [&]() {
    return causal ? launch_flashinfer<flashinfer::MaskMode::kCausal>(params_fi)
                  : launch_flashinfer<flashinfer::MaskMode::kNone>(params_fi);
  };

  // Correctness pass (one launch each).
  CUDA_CHECK(launch_a());
  CUDA_CHECK(launch_b());
  CUDA_CHECK(cudaDeviceSynchronize());

  BenchResult res{};
  CUDA_CHECK(cudaMemcpy(h_o.data(), d_o_v18, q_elements * sizeof(half),
                        cudaMemcpyDeviceToHost));
  res.v18_err = validate_samples(h_q, h_k, h_v, h_o, sequence, query_heads,
                                 kv_heads, causal);
  CUDA_CHECK(cudaMemcpy(h_o.data(), d_o_fi, q_elements * sizeof(half),
                        cudaMemcpyDeviceToHost));
  res.fi_err = validate_samples(h_q, h_k, h_v, h_o, sequence, query_heads,
                                kv_heads, causal);
  res.v18_pass = res.v18_err < 2e-2;
  res.fi_pass = res.fi_err < 2e-2;

  // Timing: 10 warmup launches each, then 5 interleaved blocks of 20.
  constexpr int kWarmup = 10, kBlocks = 5, kItersPerBlock = 20;
  for (int i = 0; i < kWarmup; ++i) {
    CUDA_CHECK(launch_a());
    CUDA_CHECK(launch_b());
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  double ms_a = 0.0, ms_b = 0.0;
  GpuTimer timer;
  for (int b = 0; b < kBlocks; ++b) {
    timer.start();
    for (int i = 0; i < kItersPerBlock; ++i) CUDA_CHECK(launch_a());
    timer.stop();
    timer.sync();
    ms_a += timer.elapsed_millis();
    timer.start();
    for (int i = 0; i < kItersPerBlock; ++i) CUDA_CHECK(launch_b());
    timer.stop();
    timer.sync();
    ms_b += timer.elapsed_millis();
  }
  res.v18_ms = ms_a / (kBlocks * kItersPerBlock);
  res.fi_ms = ms_b / (kBlocks * kItersPerBlock);

  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_k));
  CUDA_CHECK(cudaFree(d_v));
  CUDA_CHECK(cudaFree(d_o_v18));
  CUDA_CHECK(cudaFree(d_o_fi));
  return res;
}

int main(int argc, char** argv) {
  std::printf(
      "=== CuTe v18 fused RoPE vs FlashInfer (kRoPELlama, FP32-QK) ===\n"
      "D=%u FP16, rope_theta=%.0f, rope_scale=%.0f; sampled FP32 reference, "
      "threshold 2e-2\n\n",
      kHeadDim, double(kRopeTheta), double(kRopeScale));
  std::printf(
      "|    S |  Hq | Hkv | causal | v18 (ms) | FlashInfer (ms) | speedup "
      "| v18 err | FI err | result |\n");

  auto run_and_print = [](int s, int hq, int hkv, bool causal) {
    BenchResult r = run_config(s, hq, hkv, causal);
    const bool ok = r.v18_pass && r.fi_pass;
    std::printf(
        "| %4d | %3d | %3d | %6s | %8.3f | %15.3f | %6.2fx | %.1e | %.1e | "
        "%s |\n",
        s, hq, hkv, causal ? "yes" : "no", r.v18_ms, r.fi_ms,
        r.fi_ms / r.v18_ms, r.v18_err, r.fi_err,
        ok ? "PASS" : (r.v18_pass ? "FAIL(FI)" : "FAIL(v18)"));
    std::fflush(stdout);
    return ok;
  };

  bool all_ok = true;
  if (argc >= 4) {
    const int s = parse_positive(argv[1], "sequence");
    const int hq = parse_positive(argv[2], "query_heads");
    const int hkv = parse_positive(argv[3], "kv_heads");
    bool causal = true;
    if (argc == 5) causal = std::strtol(argv[4], nullptr, 10) != 0;
    if (hq % hkv != 0) {
      std::fprintf(stderr, "query_heads must be divisible by kv_heads\n");
      return EXIT_FAILURE;
    }
    all_ok = run_and_print(s, hq, hkv, causal);
  } else {
    const int configs[][3] = {{128, 32, 8},  {256, 32, 8},  {512, 32, 8},
                              {1000, 32, 8}, {1024, 32, 8}, {2048, 32, 8},
                              {4096, 32, 8}, {1024, 32, 32}, {1024, 32, 1},
                              {1024, 16, 4}};
    for (auto& c : configs) all_ok &= run_and_print(c[0], c[1], c[2], true);
    all_ok &= run_and_print(1024, 32, 8, false);
  }
  return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
