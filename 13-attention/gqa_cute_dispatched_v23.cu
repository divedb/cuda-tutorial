/*
 * Correctness + performance benchmark for soft-capped prefill: CuTe v23 vs
 * FlashInfer's SinglePrefillWithKVCacheDispatched with
 * DefaultAttention<use_logits_soft_cap=true> (PosEncodingMode::kRoPELlama).
 *
 * soft_cap > 0 squashes each logit through
 * cap * tanh(raw * sm_scale / cap) before the softmax (Gemma-style);
 * soft_cap = 0 disables capping. Composes with v22's sliding window
 * (window_left), v21's explicit RoPE offsets, and v20's unequal lengths --
 * the matching FlashInfer variant (window x cap) is selected per config.
 * Both kernels are validated against a cap- and window-aware FP32
 * reference on sampled rows; timing interleaves the two implementations.
 *
 * Usage:
 *   gqa_cute_dispatched_v23              # config sweep
 *   gqa_cute_dispatched_v23 qo kv Hq Hkv [causal [window_left [soft_cap [q_off k_off]]]]
 */

#include "cute_single_prefill_v23.cuh"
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
#include <type_traits>
#include <vector>

constexpr uint32_t kHeadDim = 128;
constexpr float kRopeTheta = 10000.0f;
constexpr float kRopeScale = 1.0f;
constexpr int32_t kImplicit = cute_dispatch::kImplicitQRopeOffsetV23;

using AttentionParams = flashinfer::SinglePrefillParams<half, half, half>;
template <bool kWindow, bool kCap>
using Variant = flashinfer::DefaultAttention<
    /*use_custom_mask=*/false, kWindow, kCap, /*use_alibi=*/false>;

template <flashinfer::MaskMode kMaskMode, typename Var>
static cudaError_t launch_cute_v23(AttentionParams params, int32_t q_off,
                                   int32_t k_off,
                                   cudaStream_t stream = nullptr) {
  return cute_dispatch::SinglePrefillWithKVCacheDispatchedV23<
      kHeadDim, kHeadDim, flashinfer::PosEncodingMode::kRoPELlama,
      /*USE_FP16_QK_REDUCTION=*/false, kMaskMode, Var>(
      params, /*tmp=*/nullptr, stream, q_off, k_off);
}

template <flashinfer::MaskMode kMaskMode, typename Var>
static cudaError_t launch_flashinfer(AttentionParams params,
                                     cudaStream_t stream = nullptr) {
  return flashinfer::SinglePrefillWithKVCacheDispatched<
      kHeadDim, kHeadDim, flashinfer::PosEncodingMode::kRoPELlama,
      /*use_fp16_qk_reduction=*/false, kMaskMode, Var>(
      params, /*tmp=*/nullptr, stream);
}

// Select mask mode + variant (window x cap) at runtime, keeping the
// template instantiation set explicit.
static cudaError_t launch_one(bool is_cute, AttentionParams params,
                              bool causal, bool windowed, bool capped,
                              int32_t q_off, int32_t k_off) {
  using MM = flashinfer::MaskMode;
  auto pick = [&](auto mask_mode) -> cudaError_t {
    constexpr MM kMM = decltype(mask_mode)::value;
    if (windowed && capped) {
      return is_cute ? launch_cute_v23<kMM, Variant<true, true>>(params, q_off, k_off)
                     : launch_flashinfer<kMM, Variant<true, true>>(params);
    } else if (windowed) {
      return is_cute ? launch_cute_v23<kMM, Variant<true, false>>(params, q_off, k_off)
                     : launch_flashinfer<kMM, Variant<true, false>>(params);
    } else if (capped) {
      return is_cute ? launch_cute_v23<kMM, Variant<false, true>>(params, q_off, k_off)
                     : launch_flashinfer<kMM, Variant<false, true>>(params);
    }
    return is_cute ? launch_cute_v23<kMM, Variant<false, false>>(params, q_off, k_off)
                   : launch_flashinfer<kMM, Variant<false, false>>(params);
  };
  return causal
      ? pick(std::integral_constant<MM, MM::kCausal>{})
      : pick(std::integral_constant<MM, MM::kNone>{});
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

static int32_t parse_int(const char* text, const char* name) {
  char* end = nullptr;
  const long value = std::strtol(text, &end, 10);
  if (*text == '\0' || *end != '\0' || value < -1000000 || value > 10000000) {
    std::fprintf(stderr, "Invalid %s: %s\n", name, text);
    std::exit(EXIT_FAILURE);
  }
  return int32_t(value);
}

static float parse_float(const char* text, const char* name) {
  char* end = nullptr;
  const double value = std::strtod(text, &end);
  if (*text == '\0' || *end != '\0' || value < 0.0 || value > 1e6) {
    std::fprintf(stderr, "Invalid %s: %s\n", name, text);
    std::exit(EXIT_FAILURE);
  }
  return float(value);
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

// Validate sampled output rows against a cap- and window-aware FP32
// reference. soft_cap > 0 applies cap * tanh(dot * scale / cap).
static double validate_samples(const std::vector<half>& q,
                               const std::vector<half>& k,
                               const std::vector<half>& v,
                               const std::vector<half>& output, int qo_len,
                               int kv_len, int query_heads, int kv_heads,
                               bool causal, int window_left, float soft_cap,
                               int32_t q_off, int32_t k_off) {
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

      const int key_lo =
          (window_left >= 0)
              ? std::max(0, query_pos + causal_offset - window_left)
              : 0;
      const int key_hi = causal ? (query_pos + causal_offset) : (kv_len - 1);
      std::vector<float> scores(key_hi - key_lo + 1);
      float maximum = -INFINITY;
      std::vector<float> k_rot(kHeadDim);
      for (int key_pos = key_lo; key_pos <= key_hi; ++key_pos) {
        const size_t kv_base =
            (size_t(key_pos) * kv_heads + kv_head) * kHeadDim;
        for (uint32_t d = 0; d < kHeadDim; ++d)
          k_rot[d] = __half2float(k[kv_base + d]);
        rotate_rope(k_rot, key_pos + int(k_off));
        float dot = 0.0f;
        for (uint32_t d = 0; d < kHeadDim; ++d) dot += q_rot[d] * k_rot[d];
        float logit = dot * scale;
        if (soft_cap > 0.0f) logit = soft_cap * std::tanh(logit / soft_cap);
        scores[key_pos - key_lo] = logit;
        maximum = std::max(maximum, logit);
      }
      float denominator = 0.0f;
      for (float& score : scores) {
        score = std::exp(score - maximum);
        denominator += score;
      }
      for (uint32_t d = 0; d < kHeadDim; ++d) {
        float expected = 0.0f;
        for (int key_pos = key_lo; key_pos <= key_hi; ++key_pos) {
          const size_t v_index =
              (size_t(key_pos) * kv_heads + kv_head) * kHeadDim + d;
          expected += scores[key_pos - key_lo] * __half2float(v[v_index]);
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
  double v23_ms, fi_ms;
  double v23_err, fi_err;
  bool v23_pass, fi_pass;
};

static BenchResult run_config(int qo_len, int kv_len, int query_heads,
                              int kv_heads, bool causal, int window_left,
                              float soft_cap, int32_t q_off, int32_t k_off) {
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
  half *d_o_v23 = nullptr, *d_o_fi = nullptr;
  CUDA_CHECK(cudaMalloc(&d_q, q_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_k, kv_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_v, kv_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_o_v23, q_elements * sizeof(half)));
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
        kHeadDim, window_left, soft_cap,
        /*sm_scale=*/1.0f / std::sqrt(float(kHeadDim)), kRopeScale,
        kRopeTheta);
  };
  AttentionParams params_v23 = make_params(d_o_v23);
  AttentionParams params_fi = make_params(d_o_fi);

  const bool windowed = window_left >= 0;
  const bool capped = soft_cap > 0.0f;
  auto launch_a = [&]() {
    return launch_one(true, params_v23, causal, windowed, capped, q_off,
                      k_off);
  };
  auto launch_b = [&]() {
    return launch_one(false, params_fi, causal, windowed, capped, 0, 0);
  };

  // Correctness pass (one launch each).
  CUDA_CHECK(launch_a());
  CUDA_CHECK(launch_b());
  CUDA_CHECK(cudaDeviceSynchronize());

  BenchResult res{};
  CUDA_CHECK(cudaMemcpy(h_o.data(), d_o_v23, q_elements * sizeof(half),
                        cudaMemcpyDeviceToHost));
  res.v23_err =
      validate_samples(h_q, h_k, h_v, h_o, qo_len, kv_len, query_heads,
                       kv_heads, causal, window_left, soft_cap, q_off_eff,
                       k_off);
  CUDA_CHECK(cudaMemcpy(h_o.data(), d_o_fi, q_elements * sizeof(half),
                        cudaMemcpyDeviceToHost));
  // FlashInfer always follows the implicit RoPE convention.
  res.fi_err =
      validate_samples(h_q, h_k, h_v, h_o, qo_len, kv_len, query_heads,
                       kv_heads, causal, window_left, soft_cap,
                       kv_len - qo_len, 0);
  res.v23_pass = res.v23_err < 2e-2;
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
  res.v23_ms = ms_a / (kBlocks * kItersPerBlock);
  res.fi_ms = ms_b / (kBlocks * kItersPerBlock);

  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_k));
  CUDA_CHECK(cudaFree(d_v));
  CUDA_CHECK(cudaFree(d_o_v23));
  CUDA_CHECK(cudaFree(d_o_fi));
  return res;
}

int main(int argc, char** argv) {
  std::printf(
      "=== CuTe v23 logits soft cap vs FlashInfer (kRoPELlama) ===\n"
      "D=%u FP16, rope_theta=%.0f, rope_scale=%.0f; cap>0 applies "
      "cap*tanh(logit/cap); cap=0 disables; threshold 2e-2\n\n",
      kHeadDim, double(kRopeTheta), double(kRopeScale));
  std::printf(
      "|   qo |   kv |  Hq | Hkv | causal |   wl |  cap | v23 (ms) | "
      "FlashInfer (ms) | speedup | v23 err | FI err | result |\n");

  auto run_and_print = [](int qo, int kv, int hq, int hkv, bool causal,
                          int wl, float cap, int32_t q_off, int32_t k_off) {
    BenchResult r =
        run_config(qo, kv, hq, hkv, causal, wl, cap, q_off, k_off);
    const bool ok = r.v23_pass && r.fi_pass;
    std::printf(
        "| %4d | %4d | %3d | %3d | %6s | %4d | %4.0f | %8.3f | %15.3f | "
        "%6.2fx | %.1e | %.1e | %s |\n",
        qo, kv, hq, hkv, causal ? "yes" : "no", wl, double(cap), r.v23_ms,
        r.fi_ms, r.fi_ms / r.v23_ms, r.v23_err, r.fi_err,
        ok ? "PASS" : (r.v23_pass ? "FAIL(FI)" : "FAIL(v23)"));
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
    int wl = -1;
    float cap = 0.0f;
    int32_t q_off = kImplicit, k_off = 0;
    if (argc >= 6) causal = std::strtol(argv[5], nullptr, 10) != 0;
    if (argc >= 7) wl = parse_int(argv[6], "window_left");
    if (argc >= 8) cap = parse_float(argv[7], "soft_cap");
    if (argc >= 9) q_off = parse_int(argv[8], "q_off");
    if (argc >= 10) k_off = parse_int(argv[9], "k_off");
    if (hq % hkv != 0) {
      std::fprintf(stderr, "query_heads must be divisible by kv_heads\n");
      return EXIT_FAILURE;
    }
    if (causal && kv < qo) {
      std::fprintf(stderr, "causal requires kv_len >= qo_len\n");
      return EXIT_FAILURE;
    }
    all_ok = run_and_print(qo, kv, hq, hkv, causal, wl, cap, q_off, k_off);
  } else if (argc != 1) {
    std::fprintf(stderr,
                 "Usage: %s [qo_len kv_len query_heads kv_heads [causal "
                 "[window_left [soft_cap [q_off k_off]]]]]\n",
                 argv[0]);
    return EXIT_FAILURE;
  } else {
    struct Cfg { int qo, kv, hq, hkv; bool causal; int wl; float cap; };
    const Cfg configs[] = {
        // Uncapped regression (must match v22).
        {1024, 1024, 32, 8, true, -1, 0.0f},
        // Gemma-style caps.
        {1024, 1024, 32, 8, true, -1, 30.0f},
        {1024, 1024, 32, 8, true, -1, 50.0f},
        // Tiny cap stresses the tanh saturation region.
        {1024, 1024, 32, 8, true, -1, 1.0f},
        // Long sequence and chunked prefill with cap.
        {4096, 4096, 32, 8, true, -1, 30.0f},
        {128, 4096, 32, 8, true, -1, 30.0f},
        // Cap composed with sliding window.
        {1024, 1024, 32, 8, true, 256, 30.0f},
        {4096, 4096, 32, 8, true, 128, 30.0f},
        // Non-causal and MHA.
        {1024, 1024, 32, 8, false, -1, 30.0f},
        {1024, 1024, 32, 32, true, -1, 30.0f},
    };
    for (const Cfg& c : configs)
      all_ok &= run_and_print(c.qo, c.kv, c.hq, c.hkv, c.causal, c.wl,
                              c.cap, kImplicit, 0);
  }
  return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
