/*
 * Correctness + performance benchmark for explicit-RoPE-offset prefill:
 * CuTe v21 vs FlashInfer's SinglePrefillWithKVCacheDispatched
 * (PosEncodingMode::kRoPELlama).
 *
 * v21 rotates query row i at position q_rope_offset + i and key row j at
 * k_rope_offset + j; the defaults reproduce the implicit right-aligned
 * convention (q_rope_offset = kv_len - qo_len, k_rope_offset = 0). v21 is
 * validated against a CPU FP32 reference computed at the EXPLICIT offsets.
 * FlashInfer has no offset parameters, so it is always validated against
 * the implicit convention; its timing column stays comparable because
 * offsets only change rotation angles, not work. When the explicit offsets
 * equal the implicit values -- or differ from them by a common shift, which
 * leaves RoPE scores mathematically unchanged -- the two references
 * coincide and the v21/FlashInfer outputs should agree.
 *
 * Usage:
 *   gqa_cute_dispatched_v21                                  # config sweep
 *   gqa_cute_dispatched_v21 qo kv Hq Hkv [causal [q_off k_off]]
 */

#include "cute_single_prefill_v21.cuh"
#include "helpers.h"
#include "timing.h"

#include <cuda_fp16.h>
#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/prefill.cuh>
#include <flashinfer/attention/variants.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

constexpr uint32_t kHeadDim = 128;
constexpr float kRopeTheta = 10000.0f;
constexpr float kRopeScale = 1.0f;
constexpr int32_t kImplicit = cute_dispatch::kImplicitQRopeOffsetV21;

using AttentionParams = flashinfer::SinglePrefillParams<half, half, half>;
using AttentionVariant = flashinfer::DefaultAttention<
    /*use_custom_mask=*/false, /*use_sliding_window=*/false,
    /*use_logits_soft_cap=*/false, /*use_alibi=*/false>;

template <flashinfer::MaskMode kMaskMode>
static cudaError_t launch_cute_v21(AttentionParams params, int32_t q_off,
                                   int32_t k_off,
                                   cudaStream_t stream = nullptr) {
  return cute_dispatch::SinglePrefillWithKVCacheDispatchedV21<
      kHeadDim, kHeadDim, flashinfer::PosEncodingMode::kRoPELlama,
      /*USE_FP16_QK_REDUCTION=*/false, kMaskMode, AttentionVariant>(
      params, /*tmp=*/nullptr, stream, q_off, k_off);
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

static int32_t parse_offset(const char* text, const char* name) {
  char* end = nullptr;
  const long value = std::strtol(text, &end, 10);
  if (*text == '\0' || *end != '\0' || value < -1000000 || value > 10000000) {
    std::fprintf(stderr, "Invalid %s: %s\n", name, text);
    std::exit(EXIT_FAILURE);
  }
  return int32_t(value);
}

// Half-split (NeoX/Llama) RoPE rotation of one head vector at `pos`
// (any sign).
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

// Validate sampled output rows against an FP32 reference with query row i
// rotated at q_off + i and key row j rotated at k_off + j. The causal
// horizon is positional (kv_len - qo_len), independent of the offsets.
static double validate_samples(const std::vector<half>& q,
                               const std::vector<half>& k,
                               const std::vector<half>& v,
                               const std::vector<half>& output, int qo_len,
                               int kv_len, int query_heads, int kv_heads,
                               bool causal, int32_t q_off, int32_t k_off) {
  const int group_size = query_heads / kv_heads;
  const int causal_offset = kv_len - qo_len;
  const float scale = 1.0f / std::sqrt(float(kHeadDim));
  double max_abs_error = 0.0;

  constexpr int kRowSamples = 8;
  constexpr int kHeadSamples = 4;
  for (int row_sample = 0; row_sample < kRowSamples; ++row_sample) {
    const int query_pos =
        row_sample * (qo_len - 1) / std::max(kRowSamples - 1, 1);
    for (int head_sample = 0; head_sample < kHeadSamples; ++head_sample) {
      const int query_head =
          head_sample * (query_heads - 1) / std::max(kHeadSamples - 1, 1);
      const int kv_head = query_head / group_size;
      const size_t q_base =
          (size_t(query_pos) * query_heads + query_head) * kHeadDim;

      std::vector<float> q_rot(kHeadDim);
      for (uint32_t d = 0; d < kHeadDim; ++d)
        q_rot[d] = __half2float(q[q_base + d]);
      rotate_rope(q_rot, query_pos + int(q_off));

      const int key_hi = causal ? (query_pos + causal_offset) : (kv_len - 1);
      std::vector<float> scores(key_hi + 1);
      float maximum = -INFINITY;
      std::vector<float> k_rot(kHeadDim);
      for (int key_pos = 0; key_pos <= key_hi; ++key_pos) {
        const size_t kv_base =
            (size_t(key_pos) * kv_heads + kv_head) * kHeadDim;
        for (uint32_t d = 0; d < kHeadDim; ++d)
          k_rot[d] = __half2float(k[kv_base + d]);
        rotate_rope(k_rot, key_pos + int(k_off));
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
  double v21_ms, fi_ms;
  double v21_err, fi_err;
  bool v21_pass, fi_pass;
};

static BenchResult run_config(int qo_len, int kv_len, int query_heads,
                              int kv_heads, bool causal, int32_t q_off,
                              int32_t k_off) {
  const int32_t q_off_eff = (q_off == kImplicit) ? (kv_len - qo_len) : q_off;
  const size_t q_elements = size_t(qo_len) * query_heads * kHeadDim;
  const size_t kv_elements = size_t(kv_len) * kv_heads * kHeadDim;
  std::vector<half> h_q(q_elements), h_k(kv_elements), h_v(kv_elements);
  std::vector<half> h_o(q_elements);
  std::mt19937 generator(1234);
  std::uniform_real_distribution<float> distribution(-0.5f, 0.5f);
  for (half& x : h_q) x = __float2half(distribution(generator));
  for (half& x : h_k) x = __float2half(distribution(generator));
  for (half& x : h_v) x = __float2half(distribution(generator));

  half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
  half *d_o_v21 = nullptr, *d_o_fi = nullptr;
  CUDA_CHECK(cudaMalloc(&d_q, q_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_k, kv_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_v, kv_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_o_v21, q_elements * sizeof(half)));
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
        /*alibi_slopes=*/nullptr, query_heads, kv_heads, qo_len, kv_len,
        query_heads * kHeadDim, kHeadDim, kv_heads * kHeadDim, kHeadDim,
        kHeadDim, /*window_left=*/-1, /*logits_soft_cap=*/0.0f,
        /*sm_scale=*/1.0f / std::sqrt(float(kHeadDim)), kRopeScale,
        kRopeTheta);
  };
  AttentionParams params_v21 = make_params(d_o_v21);
  AttentionParams params_fi = make_params(d_o_fi);

  auto launch_a = [&]() {
    return causal
        ? launch_cute_v21<flashinfer::MaskMode::kCausal>(params_v21, q_off,
                                                         k_off)
        : launch_cute_v21<flashinfer::MaskMode::kNone>(params_v21, q_off,
                                                       k_off);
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
  CUDA_CHECK(cudaMemcpy(h_o.data(), d_o_v21, q_elements * sizeof(half),
                        cudaMemcpyDeviceToHost));
  res.v21_err = validate_samples(h_q, h_k, h_v, h_o, qo_len, kv_len,
                                 query_heads, kv_heads, causal, q_off_eff,
                                 k_off);
  CUDA_CHECK(cudaMemcpy(h_o.data(), d_o_fi, q_elements * sizeof(half),
                        cudaMemcpyDeviceToHost));
  // FlashInfer always follows the implicit convention.
  res.fi_err = validate_samples(h_q, h_k, h_v, h_o, qo_len, kv_len,
                                query_heads, kv_heads, causal,
                                kv_len - qo_len, 0);
  res.v21_pass = res.v21_err < 2e-2;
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
  res.v21_ms = ms_a / (kBlocks * kItersPerBlock);
  res.fi_ms = ms_b / (kBlocks * kItersPerBlock);

  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_k));
  CUDA_CHECK(cudaFree(d_v));
  CUDA_CHECK(cudaFree(d_o_v21));
  CUDA_CHECK(cudaFree(d_o_fi));
  return res;
}

int main(int argc, char** argv) {
  std::printf(
      "=== CuTe v21 explicit RoPE offsets vs FlashInfer (kRoPELlama) ===\n"
      "D=%u FP16, rope_theta=%.0f, rope_scale=%.0f; v21 validated at its\n"
      "explicit offsets, FlashInfer at the implicit right-aligned "
      "convention; threshold 2e-2\n\n",
      kHeadDim, double(kRopeTheta), double(kRopeScale));
  std::printf(
      "|   qo |   kv |  Hq | Hkv | causal |  q_off | k_off | v21 (ms) | "
      "FlashInfer (ms) | speedup | v21 err | FI err | result |\n");

  auto run_and_print = [](int qo, int kv, int hq, int hkv, bool causal,
                          int32_t q_off, int32_t k_off) {
    BenchResult r = run_config(qo, kv, hq, hkv, causal, q_off, k_off);
    const bool ok = r.v21_pass && r.fi_pass;
    char q_off_text[16];
    if (q_off == kImplicit)
      std::snprintf(q_off_text, sizeof q_off_text, "impl");
    else
      std::snprintf(q_off_text, sizeof q_off_text, "%d", q_off);
    std::printf(
        "| %4d | %4d | %3d | %3d | %6s | %6s | %5d | %8.3f | %15.3f | "
        "%6.2fx | %.1e | %.1e | %s |\n",
        qo, kv, hq, hkv, causal ? "yes" : "no", q_off_text, k_off, r.v21_ms,
        r.fi_ms, r.fi_ms / r.v21_ms, r.v21_err, r.fi_err,
        ok ? "PASS" : (r.v21_pass ? "FAIL(FI)" : "FAIL(v21)"));
    std::fflush(stdout);
    return ok;
  };

  bool all_ok = true;
  if (argc >= 5) {
    const int qo = parse_positive(argv[1], "qo_len");
    const int kv = parse_positive(argv[2], "kv_len");
    const int hq = parse_positive(argv[3], "query_heads");
    const int hkv = parse_positive(argv[4], "kv_heads");
    bool causal = true;
    int32_t q_off = kImplicit, k_off = 0;
    if (argc >= 6) causal = std::strtol(argv[5], nullptr, 10) != 0;
    if (argc >= 7) q_off = parse_offset(argv[6], "q_off");
    if (argc >= 8) k_off = parse_offset(argv[7], "k_off");
    if (hq % hkv != 0) {
      std::fprintf(stderr, "query_heads must be divisible by kv_heads\n");
      return EXIT_FAILURE;
    }
    if (causal && kv < qo) {
      std::fprintf(stderr, "causal requires kv_len >= qo_len\n");
      return EXIT_FAILURE;
    }
    all_ok = run_and_print(qo, kv, hq, hkv, causal, q_off, k_off);
  } else if (argc != 1) {
    std::fprintf(
        stderr, "Usage: %s [qo_len kv_len query_heads kv_heads [causal [q_off k_off]]]\n",
        argv[0]);
    return EXIT_FAILURE;
  } else {
    struct Cfg { int qo, kv, hq, hkv; bool causal; int32_t q_off, k_off; };
    const Cfg configs[] = {
        // Implicit defaults: must reproduce v20 (and agree with FlashInfer).
        {1024, 1024, 32, 8, true, kImplicit, 0},
        {128, 1024, 32, 8, true, kImplicit, 0},
        {128, 4096, 32, 8, true, kImplicit, 0},
        // Implicit values passed explicitly: identical to the row above it.
        {128, 1024, 32, 8, true, 896, 0},
        // Common shift (+4096 on both): RoPE scores depend only on position
        // differences, so output should still match the implicit reference.
        {128, 1024, 32, 8, true, 4992, 4096},
        // Chunk of a longer sequence: a 512-key window whose absolute
        // origin is 4096; the 128 queries are the window's last rows.
        {128, 512, 32, 8, true, 4480, 4096},
        // Genuinely different geometry: far-shifted queries only.
        {128, 1024, 32, 8, true, 10000, 0},
        // Negative offsets, non-causal.
        {256, 1024, 32, 8, false, -500, -200},
    };
    for (const Cfg& c : configs)
      all_ok &= run_and_print(c.qo, c.kv, c.hq, c.hkv, c.causal, c.q_off,
                              c.k_off);
  }
  return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
