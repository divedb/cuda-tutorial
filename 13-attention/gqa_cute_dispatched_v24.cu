/*
 * Correctness + performance benchmark for ALiBi prefill: CuTe v24 vs
 * FlashInfer's SinglePrefillWithKVCacheDispatched with
 * DefaultAttention<use_alibi=true>.
 *
 * With alibi enabled, each logit gains slope[query_head] * (kv_idx - q_idx)
 * on RAW row indices (FlashInfer's convention), position encoding is
 * kNone (ALiBi replaces RoPE), and the slope array is the standard
 * 2^(-8(i+1)/Hq). Without alibi the harness behaves like v23's
 * (kRoPELlama, optional window/cap). ALiBi + soft cap is not offered: the
 * v24 dispatch rejects it at compile time because FlashInfer's own variant
 * double-applies sm_scale there. Both kernels are validated against an
 * alibi-/cap-/window-aware FP32 reference on sampled rows; timing
 * interleaves the two implementations.
 *
 * Usage:
 *   gqa_cute_dispatched_v24        # config sweep
 *   gqa_cute_dispatched_v24 qo kv Hq Hkv [causal [window_left [soft_cap [alibi [q_off k_off]]]]]
 */

#include "cute_single_prefill_v24.cuh"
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
constexpr int32_t kImplicit = cute_dispatch::kImplicitQRopeOffsetV24;

using AttentionParams = flashinfer::SinglePrefillParams<half, half, half>;
template <bool kWindow, bool kCap, bool kAlibi>
using Variant = flashinfer::DefaultAttention<
    /*use_custom_mask=*/false, kWindow, kCap, kAlibi>;

template <flashinfer::MaskMode kMaskMode, flashinfer::PosEncodingMode kPE,
          typename Var>
static cudaError_t launch_cute_v24(AttentionParams params, int32_t q_off,
                                   int32_t k_off,
                                   cudaStream_t stream = nullptr) {
  return cute_dispatch::SinglePrefillWithKVCacheDispatchedV24<
      kHeadDim, kHeadDim, kPE,
      /*USE_FP16_QK_REDUCTION=*/false, kMaskMode, Var>(
      params, /*tmp=*/nullptr, stream, q_off, k_off);
}

template <flashinfer::MaskMode kMaskMode, flashinfer::PosEncodingMode kPE,
          typename Var>
static cudaError_t launch_flashinfer(AttentionParams params,
                                     cudaStream_t stream = nullptr) {
  return flashinfer::SinglePrefillWithKVCacheDispatched<
      kHeadDim, kHeadDim, kPE,
      /*use_fp16_qk_reduction=*/false, kMaskMode, Var>(
      params, /*tmp=*/nullptr, stream);
}

// Select mask mode + pos-enc + variant (window x cap x alibi) at runtime.
// Alibi runs with kNone and excludes cap; everything else runs kRoPELlama.
static cudaError_t launch_one(bool is_cute, AttentionParams params,
                              bool causal, bool windowed, bool capped,
                              bool alibi, int32_t q_off, int32_t k_off) {
  using MM = flashinfer::MaskMode;
  using PE = flashinfer::PosEncodingMode;
  auto pick = [&](auto mask_mode) -> cudaError_t {
    constexpr MM kMM = decltype(mask_mode)::value;
    if (alibi) {
      if (windowed) {
        return is_cute
            ? launch_cute_v24<kMM, PE::kNone, Variant<true, false, true>>(
                  params, q_off, k_off)
            : launch_flashinfer<kMM, PE::kNone, Variant<true, false, true>>(
                  params);
      }
      return is_cute
          ? launch_cute_v24<kMM, PE::kNone, Variant<false, false, true>>(
                params, q_off, k_off)
          : launch_flashinfer<kMM, PE::kNone, Variant<false, false, true>>(
                params);
    }
    if (windowed && capped) {
      return is_cute
          ? launch_cute_v24<kMM, PE::kRoPELlama, Variant<true, true, false>>(
                params, q_off, k_off)
          : launch_flashinfer<kMM, PE::kRoPELlama, Variant<true, true, false>>(
                params);
    } else if (windowed) {
      return is_cute
          ? launch_cute_v24<kMM, PE::kRoPELlama, Variant<true, false, false>>(
                params, q_off, k_off)
          : launch_flashinfer<kMM, PE::kRoPELlama, Variant<true, false, false>>(
                params);
    } else if (capped) {
      return is_cute
          ? launch_cute_v24<kMM, PE::kRoPELlama, Variant<false, true, false>>(
                params, q_off, k_off)
          : launch_flashinfer<kMM, PE::kRoPELlama, Variant<false, true, false>>(
                params);
    }
    return is_cute
        ? launch_cute_v24<kMM, PE::kRoPELlama, Variant<false, false, false>>(
              params, q_off, k_off)
        : launch_flashinfer<kMM, PE::kRoPELlama, Variant<false, false, false>>(
              params);
  };
  return causal ? pick(std::integral_constant<MM, MM::kCausal>{})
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

// Standard ALiBi slopes: 2^(-8(i+1)/H) for head i of H.
static std::vector<float> alibi_slopes(int query_heads) {
  std::vector<float> slopes(query_heads);
  for (int i = 0; i < query_heads; ++i) {
    slopes[i] = std::pow(2.0f, -8.0f * float(i + 1) / float(query_heads));
  }
  return slopes;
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

// Validate sampled output rows against an FP32 reference. alibi_slope,
// if non-NaN, adds slope * (kpos - qpos) on raw indices and disables RoPE.
static double validate_samples(const std::vector<half>& q,
                               const std::vector<half>& k,
                               const std::vector<half>& v,
                               const std::vector<half>& output, int qo_len,
                               int kv_len, int query_heads, int kv_heads,
                               bool causal, int window_left, float soft_cap,
                               bool alibi, const std::vector<float>& slopes,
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
      if (!alibi) rotate_rope(q_rot, query_pos + int(q_off));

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
        if (!alibi) rotate_rope(k_rot, key_pos + int(k_off));
        float dot = 0.0f;
        for (uint32_t d = 0; d < kHeadDim; ++d) dot += q_rot[d] * k_rot[d];
        float logit = dot * scale;
        if (alibi)
          logit += slopes[query_head] * float(key_pos - query_pos);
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
  double v24_ms, fi_ms;
  double v24_err, fi_err;
  bool v24_pass, fi_pass;
};

static BenchResult run_config(int qo_len, int kv_len, int query_heads,
                              int kv_heads, bool causal, int window_left,
                              float soft_cap, bool alibi, int32_t q_off,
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
  const std::vector<float> slopes = alibi_slopes(query_heads);

  half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
  half *d_o_v24 = nullptr, *d_o_fi = nullptr;
  float* d_slopes = nullptr;
  CUDA_CHECK(cudaMalloc(&d_q, q_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_k, kv_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_v, kv_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_o_v24, q_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_o_fi, q_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_slopes, query_heads * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_elements * sizeof(half),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), kv_elements * sizeof(half),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), kv_elements * sizeof(half),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_slopes, slopes.data(),
                        query_heads * sizeof(float), cudaMemcpyHostToDevice));

  auto make_params = [&](half* d_o) {
    return AttentionParams(
        d_q, d_k, d_v, /*custom_mask=*/nullptr, d_o, /*lse=*/nullptr,
        alibi ? d_slopes : nullptr, query_heads, kv_heads, qo_len, kv_len,
        query_heads * kHeadDim, kHeadDim, kv_heads * kHeadDim, kHeadDim,
        kHeadDim, window_left, soft_cap,
        /*sm_scale=*/1.0f / std::sqrt(float(kHeadDim)), kRopeScale,
        kRopeTheta);
  };
  AttentionParams params_v24 = make_params(d_o_v24);
  AttentionParams params_fi = make_params(d_o_fi);

  const bool windowed = window_left >= 0;
  const bool capped = soft_cap > 0.0f;
  auto launch_a = [&]() {
    return launch_one(true, params_v24, causal, windowed, capped, alibi,
                      q_off, k_off);
  };
  auto launch_b = [&]() {
    return launch_one(false, params_fi, causal, windowed, capped, alibi, 0,
                      0);
  };

  // Correctness pass (one launch each).
  CUDA_CHECK(launch_a());
  CUDA_CHECK(launch_b());
  CUDA_CHECK(cudaDeviceSynchronize());

  BenchResult res{};
  CUDA_CHECK(cudaMemcpy(h_o.data(), d_o_v24, q_elements * sizeof(half),
                        cudaMemcpyDeviceToHost));
  res.v24_err = validate_samples(h_q, h_k, h_v, h_o, qo_len, kv_len,
                                 query_heads, kv_heads, causal, window_left,
                                 soft_cap, alibi, slopes, q_off_eff, k_off);
  CUDA_CHECK(cudaMemcpy(h_o.data(), d_o_fi, q_elements * sizeof(half),
                        cudaMemcpyDeviceToHost));
  // FlashInfer always follows the implicit RoPE convention.
  res.fi_err = validate_samples(h_q, h_k, h_v, h_o, qo_len, kv_len,
                                query_heads, kv_heads, causal, window_left,
                                soft_cap, alibi, slopes, kv_len - qo_len, 0);
  res.v24_pass = res.v24_err < 2e-2;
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
  res.v24_ms = ms_a / (kBlocks * kItersPerBlock);
  res.fi_ms = ms_b / (kBlocks * kItersPerBlock);

  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_k));
  CUDA_CHECK(cudaFree(d_v));
  CUDA_CHECK(cudaFree(d_o_v24));
  CUDA_CHECK(cudaFree(d_o_fi));
  CUDA_CHECK(cudaFree(d_slopes));
  return res;
}

int main(int argc, char** argv) {
  std::printf(
      "=== CuTe v24 ALiBi vs FlashInfer ===\n"
      "D=%u FP16; alibi rows: PosEncodingMode::kNone, slopes 2^(-8(i+1)/Hq), "
      "bias slope*(kv_idx-q_idx); other rows: kRoPELlama; threshold 2e-2\n\n",
      kHeadDim);
  std::printf(
      "|   qo |   kv |  Hq | Hkv | causal |   wl |  cap | alibi | v24 (ms) "
      "| FlashInfer (ms) | speedup | v24 err | FI err | result |\n");

  auto run_and_print = [](int qo, int kv, int hq, int hkv, bool causal,
                          int wl, float cap, bool alibi, int32_t q_off,
                          int32_t k_off) {
    BenchResult r =
        run_config(qo, kv, hq, hkv, causal, wl, cap, alibi, q_off, k_off);
    const bool ok = r.v24_pass && r.fi_pass;
    std::printf(
        "| %4d | %4d | %3d | %3d | %6s | %4d | %4.0f | %5s | %8.3f | "
        "%15.3f | %6.2fx | %.1e | %.1e | %s |\n",
        qo, kv, hq, hkv, causal ? "yes" : "no", wl, double(cap),
        alibi ? "yes" : "no", r.v24_ms, r.fi_ms, r.fi_ms / r.v24_ms,
        r.v24_err, r.fi_err,
        ok ? "PASS" : (r.v24_pass ? "FAIL(FI)" : "FAIL(v24)"));
    std::fflush(stdout);
    return ok;
  };

  bool all_ok = true;
  if (argc >= 5) {
    const int qo = parse_positive(argv[1], "qo_len");
    const int kv = parse_positive(argv[2], "kv_len");
    const int hq = parse_positive(argv[3], "query_heads");
    const int hkv = parse_positive(argv[4], "kv_heads");
    bool causal = true, alibi = false;
    int wl = -1;
    float cap = 0.0f;
    int32_t q_off = kImplicit, k_off = 0;
    if (argc >= 6) causal = std::strtol(argv[5], nullptr, 10) != 0;
    if (argc >= 7) wl = parse_int(argv[6], "window_left");
    if (argc >= 8) cap = parse_float(argv[7], "soft_cap");
    if (argc >= 9) alibi = std::strtol(argv[8], nullptr, 10) != 0;
    if (argc >= 10) q_off = parse_int(argv[9], "q_off");
    if (argc >= 11) k_off = parse_int(argv[10], "k_off");
    if (hq % hkv != 0) {
      std::fprintf(stderr, "query_heads must be divisible by kv_heads\n");
      return EXIT_FAILURE;
    }
    if (causal && kv < qo) {
      std::fprintf(stderr, "causal requires kv_len >= qo_len\n");
      return EXIT_FAILURE;
    }
    if (alibi && cap > 0.0f) {
      std::fprintf(stderr, "alibi + soft_cap is not supported\n");
      return EXIT_FAILURE;
    }
    all_ok = run_and_print(qo, kv, hq, hkv, causal, wl, cap, alibi, q_off,
                           k_off);
  } else if (argc != 1) {
    std::fprintf(stderr,
                 "Usage: %s [qo_len kv_len query_heads kv_heads [causal "
                 "[window_left [soft_cap [alibi [q_off k_off]]]]]]\n",
                 argv[0]);
    return EXIT_FAILURE;
  } else {
    struct Cfg {
      int qo, kv, hq, hkv;
      bool causal;
      int wl;
      float cap;
      bool alibi;
    };
    const Cfg configs[] = {
        // RoPE regression rows (must match v23).
        {1024, 1024, 32, 8, true, -1, 0.0f, false},
        {1024, 1024, 32, 8, true, -1, 30.0f, false},
        // ALiBi rows (kNone position encoding).
        {1024, 1024, 32, 8, true, -1, 0.0f, true},
        {4096, 4096, 32, 8, true, -1, 0.0f, true},
        {128, 4096, 32, 8, true, -1, 0.0f, true},   // chunked prefill
        {1024, 1024, 32, 8, false, -1, 0.0f, true}, // non-causal
        {1024, 1024, 32, 32, true, -1, 0.0f, true}, // MHA
        {1024, 1024, 16, 4, true, -1, 0.0f, true},
        // ALiBi composed with the sliding window.
        {1024, 1024, 32, 8, true, 256, 0.0f, true},
        {4096, 4096, 32, 8, true, 128, 0.0f, true},
    };
    for (const Cfg& c : configs)
      all_ok &= run_and_print(c.qo, c.kv, c.hq, c.hkv, c.causal, c.wl,
                              c.cap, c.alibi, kImplicit, 0);
  }
  return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
