/*
 * Correctness + performance benchmark for custom-mask prefill: CuTe v25 vs
 * FlashInfer's SinglePrefillWithKVCacheDispatched with MaskMode::kCustom
 * and DefaultAttention<use_custom_mask=true> (PosEncodingMode::kRoPELlama).
 *
 * The custom mask is FlashInfer's bit-packed row-major layout: bit
 * (qo_idx * kv_len + kv_idx), LSB-first, 1 = attend. The sweep exercises
 * three mask shapes -- a causal-equivalent bitmap (whose output must match
 * the built-in causal path), a seeded random mask with the diagonal forced
 * on, and a block-diagonal (document) mask -- plus composition with the
 * sliding window. Both kernels are validated against a mask-aware FP32
 * reference on sampled rows; timing interleaves the two implementations.
 *
 * Usage:
 *   gqa_cute_dispatched_v25                        # config sweep
 *   gqa_cute_dispatched_v25 qo kv Hq Hkv [mask [window_left [q_off k_off]]]
 *     mask: 0 = none, 1 = causal, 2 = custom (seeded random)
 */

#include "cute_single_prefill_v25.cuh"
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
constexpr int32_t kImplicit = cute_dispatch::kImplicitQRopeOffsetV25;

enum MaskKind { kMaskNone = 0, kMaskCausal = 1, kMaskCustom = 2 };
enum CustomShape { kShapeCausalEq, kShapeRandom, kShapeBlockDiag };

using AttentionParams = flashinfer::SinglePrefillParams<half, half, half>;
template <bool kCustom, bool kWindow>
using Variant = flashinfer::DefaultAttention<
    kCustom, kWindow, /*use_logits_soft_cap=*/false, /*use_alibi=*/false>;

template <flashinfer::MaskMode kMaskMode, typename Var>
static cudaError_t launch_cute_v25(AttentionParams params, int32_t q_off,
                                   int32_t k_off,
                                   cudaStream_t stream = nullptr) {
  return cute_dispatch::SinglePrefillWithKVCacheDispatchedV25<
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

// Select mask mode + variant (custom x window) at runtime.
static cudaError_t launch_one(bool is_cute, AttentionParams params,
                              MaskKind mask, bool windowed, int32_t q_off,
                              int32_t k_off) {
  using MM = flashinfer::MaskMode;
  if (mask == kMaskCustom) {
    if (windowed) {
      return is_cute
          ? launch_cute_v25<MM::kCustom, Variant<true, true>>(params, q_off,
                                                              k_off)
          : launch_flashinfer<MM::kCustom, Variant<true, true>>(params);
    }
    return is_cute
        ? launch_cute_v25<MM::kCustom, Variant<true, false>>(params, q_off,
                                                             k_off)
        : launch_flashinfer<MM::kCustom, Variant<true, false>>(params);
  }
  auto pick = [&](auto mask_mode) -> cudaError_t {
    constexpr MM kMM = decltype(mask_mode)::value;
    if (windowed) {
      return is_cute
          ? launch_cute_v25<kMM, Variant<false, true>>(params, q_off, k_off)
          : launch_flashinfer<kMM, Variant<false, true>>(params);
    }
    return is_cute
        ? launch_cute_v25<kMM, Variant<false, false>>(params, q_off, k_off)
        : launch_flashinfer<kMM, Variant<false, false>>(params);
  };
  return (mask == kMaskCausal)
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

// Build a bit-packed mask in FlashInfer's layout. Every row keeps its
// diagonal position (clamped) valid so no row is fully masked.
static std::vector<uint8_t> make_mask(CustomShape shape, int qo_len,
                                      int kv_len) {
  const int causal_offset = kv_len - qo_len;
  std::vector<uint8_t> bits((uint64_t(qo_len) * kv_len + 7) / 8, 0);
  auto set_bit = [&](int q, int k) {
    const uint64_t off = uint64_t(q) * uint64_t(kv_len) + uint64_t(k);
    bits[off >> 3] |= uint8_t(1u << (off & 7));
  };
  std::mt19937 generator(4321);
  std::bernoulli_distribution coin(0.5);
  for (int q = 0; q < qo_len; ++q) {
    const int diag = std::min(std::max(q + causal_offset, 0), kv_len - 1);
    for (int k = 0; k < kv_len; ++k) {
      bool on = false;
      switch (shape) {
        case kShapeCausalEq:
          on = k <= q + causal_offset;
          break;
        case kShapeRandom:
          on = coin(generator) || k == diag;
          break;
        case kShapeBlockDiag:
          // 256-wide documents along the KV axis; query rows attend only
          // within their own (KV-aligned) document, causally.
          on = (k / 256 == (q + causal_offset) / 256) &&
               (k <= q + causal_offset);
          break;
      }
      if (on) set_bit(q, k);
    }
  }
  return bits;
}

static bool mask_bit(const std::vector<uint8_t>& bits, int kv_len, int q,
                     int k) {
  const uint64_t off = uint64_t(q) * uint64_t(kv_len) + uint64_t(k);
  return (bits[off >> 3] >> (off & 7)) & 1;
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

// Validate sampled output rows against a mask- and window-aware FP32
// reference. `custom` may be null (then `causal` decides the upper bound).
static double validate_samples(const std::vector<half>& q,
                               const std::vector<half>& k,
                               const std::vector<half>& v,
                               const std::vector<half>& output, int qo_len,
                               int kv_len, int query_heads, int kv_heads,
                               MaskKind mask,
                               const std::vector<uint8_t>* custom,
                               int window_left, int32_t q_off,
                               int32_t k_off) {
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
      const int key_hi = (mask == kMaskCausal)
                             ? (query_pos + causal_offset)
                             : (kv_len - 1);
      std::vector<float> scores;
      std::vector<int> key_ids;
      float maximum = -INFINITY;
      std::vector<float> k_rot(kHeadDim);
      for (int key_pos = key_lo; key_pos <= key_hi; ++key_pos) {
        if (mask == kMaskCustom &&
            !mask_bit(*custom, kv_len, query_pos, key_pos))
          continue;
        const size_t kv_base =
            (size_t(key_pos) * kv_heads + kv_head) * kHeadDim;
        for (uint32_t d = 0; d < kHeadDim; ++d)
          k_rot[d] = __half2float(k[kv_base + d]);
        rotate_rope(k_rot, key_pos + int(k_off));
        float dot = 0.0f;
        for (uint32_t d = 0; d < kHeadDim; ++d) dot += q_rot[d] * k_rot[d];
        scores.push_back(dot * scale);
        key_ids.push_back(key_pos);
        maximum = std::max(maximum, scores.back());
      }
      float denominator = 0.0f;
      for (float& score : scores) {
        score = std::exp(score - maximum);
        denominator += score;
      }
      for (uint32_t d = 0; d < kHeadDim; ++d) {
        float expected = 0.0f;
        for (size_t i = 0; i < key_ids.size(); ++i) {
          const size_t v_index =
              (size_t(key_ids[i]) * kv_heads + kv_head) * kHeadDim + d;
          expected += scores[i] * __half2float(v[v_index]);
        }
        if (denominator > 0.0f) expected /= denominator;
        max_abs_error = std::max(
            max_abs_error,
            std::abs(double(expected) - __half2float(output[q_base + d])));
      }
    }
  }
  return max_abs_error;
}

struct BenchResult {
  double v25_ms, fi_ms;
  double v25_err, fi_err;
  bool v25_pass, fi_pass;
};

static BenchResult run_config(int qo_len, int kv_len, int query_heads,
                              int kv_heads, MaskKind mask, CustomShape shape,
                              int window_left, int32_t q_off,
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
  std::vector<uint8_t> h_mask;
  if (mask == kMaskCustom) h_mask = make_mask(shape, qo_len, kv_len);

  half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
  half *d_o_v25 = nullptr, *d_o_fi = nullptr;
  uint8_t* d_mask = nullptr;
  CUDA_CHECK(cudaMalloc(&d_q, q_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_k, kv_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_v, kv_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_o_v25, q_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_o_fi, q_elements * sizeof(half)));
  CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_elements * sizeof(half),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), kv_elements * sizeof(half),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), kv_elements * sizeof(half),
                        cudaMemcpyHostToDevice));
  if (mask == kMaskCustom) {
    CUDA_CHECK(cudaMalloc(&d_mask, h_mask.size()));
    CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), h_mask.size(),
                          cudaMemcpyHostToDevice));
  }

  auto make_params = [&](half* d_o) {
    return AttentionParams(
        d_q, d_k, d_v, d_mask, d_o, /*lse=*/nullptr,
        /*alibi_slopes=*/nullptr, query_heads, kv_heads, qo_len, kv_len,
        query_heads * kHeadDim, kHeadDim, kv_heads * kHeadDim, kHeadDim,
        kHeadDim, window_left, /*logits_soft_cap=*/0.0f,
        /*sm_scale=*/1.0f / std::sqrt(float(kHeadDim)), kRopeScale,
        kRopeTheta);
  };
  AttentionParams params_v25 = make_params(d_o_v25);
  AttentionParams params_fi = make_params(d_o_fi);

  const bool windowed = window_left >= 0;
  auto launch_a = [&]() {
    return launch_one(true, params_v25, mask, windowed, q_off, k_off);
  };
  auto launch_b = [&]() {
    return launch_one(false, params_fi, mask, windowed, 0, 0);
  };

  // Correctness pass (one launch each).
  CUDA_CHECK(launch_a());
  CUDA_CHECK(launch_b());
  CUDA_CHECK(cudaDeviceSynchronize());

  BenchResult res{};
  CUDA_CHECK(cudaMemcpy(h_o.data(), d_o_v25, q_elements * sizeof(half),
                        cudaMemcpyDeviceToHost));
  res.v25_err = validate_samples(h_q, h_k, h_v, h_o, qo_len, kv_len,
                                 query_heads, kv_heads, mask, &h_mask,
                                 window_left, q_off_eff, k_off);
  CUDA_CHECK(cudaMemcpy(h_o.data(), d_o_fi, q_elements * sizeof(half),
                        cudaMemcpyDeviceToHost));
  // FlashInfer always follows the implicit RoPE convention.
  res.fi_err = validate_samples(h_q, h_k, h_v, h_o, qo_len, kv_len,
                                query_heads, kv_heads, mask, &h_mask,
                                window_left, kv_len - qo_len, 0);
  res.v25_pass = res.v25_err < 2e-2;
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
  res.v25_ms = ms_a / (kBlocks * kItersPerBlock);
  res.fi_ms = ms_b / (kBlocks * kItersPerBlock);

  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_k));
  CUDA_CHECK(cudaFree(d_v));
  CUDA_CHECK(cudaFree(d_o_v25));
  CUDA_CHECK(cudaFree(d_o_fi));
  if (d_mask != nullptr) CUDA_CHECK(cudaFree(d_mask));
  return res;
}

int main(int argc, char** argv) {
  std::printf(
      "=== CuTe v25 custom masks vs FlashInfer (kRoPELlama) ===\n"
      "D=%u FP16; mask bit (q*kv_len+k), LSB-first, 1 = attend; "
      "threshold 2e-2\n\n",
      kHeadDim);
  std::printf(
      "|   qo |   kv |  Hq | Hkv |      mask |   wl | v25 (ms) | "
      "FlashInfer (ms) | speedup | v25 err | FI err | result |\n");

  auto run_and_print = [](int qo, int kv, int hq, int hkv, MaskKind mask,
                          CustomShape shape, int wl, int32_t q_off,
                          int32_t k_off) {
    BenchResult r =
        run_config(qo, kv, hq, hkv, mask, shape, wl, q_off, k_off);
    const bool ok = r.v25_pass && r.fi_pass;
    const char* mask_name =
        mask == kMaskNone
            ? "none"
            : mask == kMaskCausal
                  ? "causal"
                  : shape == kShapeCausalEq
                        ? "cust-caus"
                        : shape == kShapeRandom ? "cust-rand" : "cust-docs";
    std::printf(
        "| %4d | %4d | %3d | %3d | %9s | %4d | %8.3f | %15.3f | %6.2fx | "
        "%.1e | %.1e | %s |\n",
        qo, kv, hq, hkv, mask_name, wl, r.v25_ms, r.fi_ms,
        r.fi_ms / r.v25_ms, r.v25_err, r.fi_err,
        ok ? "PASS" : (r.v25_pass ? "FAIL(FI)" : "FAIL(v25)"));
    std::fflush(stdout);
    return ok;
  };

  bool all_ok = true;
  if (argc >= 5) {
    const int qo = parse_positive(argv[1], "qo_len");
    const int kv = parse_positive(argv[2], "kv_len");
    const int hq = parse_positive(argv[3], "query_heads");
    const int hkv = parse_positive(argv[4], "kv_heads");
    MaskKind mask = kMaskCausal;
    int wl = -1;
    int32_t q_off = kImplicit, k_off = 0;
    if (argc >= 6) {
      const long m = std::strtol(argv[5], nullptr, 10);
      if (m < 0 || m > 2) {
        std::fprintf(stderr, "mask must be 0 (none), 1 (causal), 2 (custom)\n");
        return EXIT_FAILURE;
      }
      mask = MaskKind(m);
    }
    if (argc >= 7) wl = parse_int(argv[6], "window_left");
    if (argc >= 8) q_off = parse_int(argv[7], "q_off");
    if (argc >= 9) k_off = parse_int(argv[8], "k_off");
    if (hq % hkv != 0) {
      std::fprintf(stderr, "query_heads must be divisible by kv_heads\n");
      return EXIT_FAILURE;
    }
    if (mask == kMaskCausal && kv < qo) {
      std::fprintf(stderr, "causal requires kv_len >= qo_len\n");
      return EXIT_FAILURE;
    }
    all_ok = run_and_print(qo, kv, hq, hkv, mask, kShapeRandom, wl, q_off,
                           k_off);
  } else if (argc != 1) {
    std::fprintf(stderr,
                 "Usage: %s [qo_len kv_len query_heads kv_heads [mask "
                 "[window_left [q_off k_off]]]]\n  mask: 0=none 1=causal "
                 "2=custom(random)\n",
                 argv[0]);
    return EXIT_FAILURE;
  } else {
    struct Cfg {
      int qo, kv, hq, hkv;
      MaskKind mask;
      CustomShape shape;
      int wl;
    };
    const Cfg configs[] = {
        // Built-in causal regression, then the same pattern as a custom
        // bitmap: outputs must agree with the same reference.
        {1024, 1024, 32, 8, kMaskCausal, kShapeCausalEq, -1},
        {1024, 1024, 32, 8, kMaskCustom, kShapeCausalEq, -1},
        // Random and block-diagonal (document) masks.
        {1024, 1024, 32, 8, kMaskCustom, kShapeRandom, -1},
        {1024, 1024, 32, 8, kMaskCustom, kShapeBlockDiag, -1},
        {2048, 2048, 32, 8, kMaskCustom, kShapeRandom, -1},
        // Unequal lengths and MHA.
        {128, 1024, 32, 8, kMaskCustom, kShapeRandom, -1},
        {1024, 1024, 32, 32, kMaskCustom, kShapeRandom, -1},
        // Custom mask composed with the sliding window.
        {1024, 1024, 32, 8, kMaskCustom, kShapeRandom, 256},
    };
    for (const Cfg& c : configs)
      all_ok &= run_and_print(c.qo, c.kv, c.hq, c.hkv, c.mask, c.shape,
                              c.wl, kImplicit, 0);
  }
  return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
