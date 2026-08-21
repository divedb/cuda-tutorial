/*
 * Correctness + performance benchmark for split-KV decode: CuTe v26 vs
 * FlashInfer's SinglePrefillWithKVCacheDispatched, BOTH given a split-KV
 * workspace (tmp != nullptr) so each dispatch may partition the KV range
 * when the base grid cannot fill the GPU (PosEncodingMode::kRoPELlama).
 *
 * The sweep focuses on decode-shaped work -- qo_len of 1..128 against long
 * KV histories -- plus an equal-length regression row where neither side
 * splits. Both kernels are validated against a window-aware RoPE FP32
 * reference on sampled rows; timing interleaves the two implementations.
 *
 * Usage:
 *   gqa_cute_dispatched_v26                       # config sweep
 *   gqa_cute_dispatched_v26 qo kv Hq Hkv [causal [window_left [q_off k_off]]]
 */

#include "cute_single_prefill_v26.cuh"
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
constexpr int32_t kImplicit = cute_dispatch::kImplicitQRopeOffsetV26;

using AttentionParams = flashinfer::SinglePrefillParams<half, half, half>;
using VariantNoWindow = flashinfer::DefaultAttention<false, false, false, false>;
using VariantWindow = flashinfer::DefaultAttention<false, true, false, false>;

template <flashinfer::MaskMode kMaskMode, typename Var>
static cudaError_t launch_cute_v26(AttentionParams params, half* tmp,
                                   int32_t q_off, int32_t k_off,
                                   cudaStream_t stream = nullptr) {
  return cute_dispatch::SinglePrefillWithKVCacheDispatchedV26<
      kHeadDim, kHeadDim, flashinfer::PosEncodingMode::kRoPELlama,
      /*USE_FP16_QK_REDUCTION=*/false, kMaskMode, Var>(
      params, tmp, stream, q_off, k_off);
}

template <flashinfer::MaskMode kMaskMode, typename Var>
static cudaError_t launch_flashinfer(AttentionParams params, half* tmp,
                                     cudaStream_t stream = nullptr) {
  return flashinfer::SinglePrefillWithKVCacheDispatched<
      kHeadDim, kHeadDim, flashinfer::PosEncodingMode::kRoPELlama,
      /*use_fp16_qk_reduction=*/false, kMaskMode, Var>(params, tmp, stream);
}

static cudaError_t launch_one(bool is_cute, AttentionParams params, half* tmp,
                              bool causal, bool windowed, int32_t q_off,
                              int32_t k_off) {
  using MM = flashinfer::MaskMode;
  auto pick = [&](auto mask_mode) -> cudaError_t {
    constexpr MM kMM = decltype(mask_mode)::value;
    if (windowed) {
      return is_cute
          ? launch_cute_v26<kMM, VariantWindow>(params, tmp, q_off, k_off)
          : launch_flashinfer<kMM, VariantWindow>(params, tmp);
    }
    return is_cute
        ? launch_cute_v26<kMM, VariantNoWindow>(params, tmp, q_off, k_off)
        : launch_flashinfer<kMM, VariantNoWindow>(params, tmp);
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

// Validate sampled output rows against a window-aware RoPE FP32 reference.
static double validate_samples(const std::vector<half>& q,
                               const std::vector<half>& k,
                               const std::vector<half>& v,
                               const std::vector<half>& output, int qo_len,
                               int kv_len, int query_heads, int kv_heads,
                               bool causal, int window_left, int32_t q_off,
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
        scores[key_pos - key_lo] = dot * scale;
        maximum = std::max(maximum, scores[key_pos - key_lo]);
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
  double v26_ms, fi_ms;
  double v26_err, fi_err;
  bool v26_pass, fi_pass;
};

static BenchResult run_config(int qo_len, int kv_len, int query_heads,
                              int kv_heads, bool causal, int window_left,
                              int32_t q_off, int32_t k_off) {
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

  // Workspace sized for the most chunks either implementation could use:
  // capacity ~4 CTAs/SM against the smaller of the two base grids.
  int num_sm = 0;
  {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&num_sm, cudaDevAttrMultiProcessorCount, dev);
  }
  const int group = query_heads / kv_heads;
  const int base_mine = ((qo_len + 63) / 64) * query_heads;
  const int base_fi = kv_heads * ((qo_len * group + 127) / 128);
  const int chunks_alloc = std::min(
      cute_dispatch::kMaxSplitChunksV26,
      std::max(1, 4 * num_sm / std::max(1, std::min(base_mine, base_fi))));
  const size_t tmp_bytes = cute_dispatch::SplitKVWorkspaceBytesV26(
      qo_len, query_heads, kHeadDim, chunks_alloc);

  half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
  half *d_o_v26 = nullptr, *d_o_fi = nullptr;
  half *d_tmp_v26 = nullptr, *d_tmp_fi = nullptr;
  CUDA_CHECK(cudaMalloc(&d_q, q_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_k, kv_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_v, kv_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_o_v26, q_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_o_fi, q_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_tmp_v26, tmp_bytes));
  CUDA_CHECK(cudaMalloc(&d_tmp_fi, tmp_bytes));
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
        kHeadDim, window_left, /*logits_soft_cap=*/0.0f,
        /*sm_scale=*/1.0f / std::sqrt(float(kHeadDim)), kRopeScale,
        kRopeTheta);
  };
  AttentionParams params_v26 = make_params(d_o_v26);
  AttentionParams params_fi = make_params(d_o_fi);

  const bool windowed = window_left >= 0;
  auto launch_a = [&]() {
    return launch_one(true, params_v26, d_tmp_v26, causal, windowed, q_off,
                      k_off);
  };
  auto launch_b = [&]() {
    return launch_one(false, params_fi, d_tmp_fi, causal, windowed, 0, 0);
  };

  // Correctness pass (one launch each).
  CUDA_CHECK(launch_a());
  CUDA_CHECK(launch_b());
  CUDA_CHECK(cudaDeviceSynchronize());

  BenchResult res{};
  CUDA_CHECK(cudaMemcpy(h_o.data(), d_o_v26, q_elements * sizeof(half),
                        cudaMemcpyDeviceToHost));
  res.v26_err = validate_samples(h_q, h_k, h_v, h_o, qo_len, kv_len,
                                 query_heads, kv_heads, causal, window_left,
                                 q_off_eff, k_off);
  CUDA_CHECK(cudaMemcpy(h_o.data(), d_o_fi, q_elements * sizeof(half),
                        cudaMemcpyDeviceToHost));
  // FlashInfer always follows the implicit RoPE convention.
  res.fi_err = validate_samples(h_q, h_k, h_v, h_o, qo_len, kv_len,
                                query_heads, kv_heads, causal, window_left,
                                kv_len - qo_len, 0);
  res.v26_pass = res.v26_err < 2e-2;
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
  res.v26_ms = ms_a / (kBlocks * kItersPerBlock);
  res.fi_ms = ms_b / (kBlocks * kItersPerBlock);

  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_k));
  CUDA_CHECK(cudaFree(d_v));
  CUDA_CHECK(cudaFree(d_o_v26));
  CUDA_CHECK(cudaFree(d_o_fi));
  CUDA_CHECK(cudaFree(d_tmp_v26));
  CUDA_CHECK(cudaFree(d_tmp_fi));
  return res;
}

int main(int argc, char** argv) {
  std::printf(
      "=== CuTe v26 split-KV decode vs FlashInfer (kRoPELlama) ===\n"
      "D=%u FP16; BOTH implementations receive a split-KV workspace; "
      "threshold 2e-2\n\n",
      kHeadDim);
  std::printf(
      "|   qo |    kv |  Hq | Hkv | causal |   wl | v26 (ms) | "
      "FlashInfer (ms) | speedup | v26 err | FI err | result |\n");

  auto run_and_print = [](int qo, int kv, int hq, int hkv, bool causal,
                          int wl, int32_t q_off, int32_t k_off) {
    BenchResult r = run_config(qo, kv, hq, hkv, causal, wl, q_off, k_off);
    const bool ok = r.v26_pass && r.fi_pass;
    std::printf(
        "| %4d | %5d | %3d | %3d | %6s | %4d | %8.3f | %15.3f | %6.2fx | "
        "%.1e | %.1e | %s |\n",
        qo, kv, hq, hkv, causal ? "yes" : "no", wl, r.v26_ms, r.fi_ms,
        r.fi_ms / r.v26_ms, r.v26_err, r.fi_err,
        ok ? "PASS" : (r.v26_pass ? "FAIL(FI)" : "FAIL(v26)"));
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
    int32_t q_off = kImplicit, k_off = 0;
    if (argc >= 6) causal = std::strtol(argv[5], nullptr, 10) != 0;
    if (argc >= 7) wl = parse_int(argv[6], "window_left");
    if (argc >= 8) q_off = parse_int(argv[7], "q_off");
    if (argc >= 9) k_off = parse_int(argv[8], "k_off");
    if (hq % hkv != 0) {
      std::fprintf(stderr, "query_heads must be divisible by kv_heads\n");
      return EXIT_FAILURE;
    }
    if (causal && kv < qo) {
      std::fprintf(stderr, "causal requires kv_len >= qo_len\n");
      return EXIT_FAILURE;
    }
    all_ok = run_and_print(qo, kv, hq, hkv, causal, wl, q_off, k_off);
  } else if (argc != 1) {
    std::fprintf(stderr,
                 "Usage: %s [qo_len kv_len query_heads kv_heads [causal "
                 "[window_left [q_off k_off]]]]\n",
                 argv[0]);
    return EXIT_FAILURE;
  } else {
    struct Cfg { int qo, kv, hq, hkv; bool causal; int wl; };
    const Cfg configs[] = {
        // The decode cases that motivated split-KV.
        {1, 1024, 32, 8, true, -1},
        {1, 4096, 32, 8, true, -1},
        {1, 16384, 32, 8, true, -1},
        {1, 4096, 32, 1, true, -1},   // MQA decode
        // Small-chunk speculative shapes.
        {4, 4096, 32, 8, true, -1},
        {16, 4096, 32, 8, true, -1},
        {64, 4096, 32, 8, true, -1},
        {128, 4096, 32, 8, true, -1}, // split boundary
        // Split composed with a sliding window.
        {1, 16384, 32, 8, true, 4096},
        // Equal-length regression: neither side splits.
        {1024, 1024, 32, 8, true, -1},
    };
    for (const Cfg& c : configs)
      all_ok &= run_and_print(c.qo, c.kv, c.hq, c.hkv, c.causal, c.wl,
                              kImplicit, 0);
  }
  return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
