/*
 * FlashInfer C++ example: prompt prefill followed by one decode step.
 *
 * The application owns and updates the contiguous NHD KV cache. FlashInfer
 * reads that cache but does not append K/V on the application's behalf.
 * Both launches fuse Llama RoPE into attention, so the cache stores unrotated K.
 */

#include "helpers.h"

#include <cuda_fp16.h>
#include <flashinfer/attention/decode.cuh>
#include <flashinfer/attention/default_decode_params.cuh>
#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/prefill.cuh>
#include <flashinfer/attention/variants.cuh>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kQueryHeads = 8;
constexpr uint32_t kKvHeads = 2;
constexpr uint32_t kPromptLength = 128;
constexpr uint32_t kCacheCapacity = kPromptLength + 1;
constexpr float kRopeScale = 1.0f;
constexpr float kRopeTheta = 10000.0f;

using PrefillParams = flashinfer::SinglePrefillParams<half, half, half>;
using DecodeParams = flashinfer::SingleDecodeParams<half, half, half>;
using AttentionVariant = flashinfer::DefaultAttention<false, false, false, false>;

static cudaError_t prefill(PrefillParams params, cudaStream_t stream = nullptr) {
  return flashinfer::SinglePrefillWithKVCacheDispatched<
      kHeadDim, kHeadDim, flashinfer::PosEncodingMode::kRoPELlama,
      /*use_fp16_qk_reduction=*/false, flashinfer::MaskMode::kCausal,
      AttentionVariant>(params, /*tmp=*/nullptr, stream);
}

static cudaError_t decode(DecodeParams params, cudaStream_t stream = nullptr) {
  return flashinfer::SingleDecodeWithKVCacheDispatched<
      kHeadDim, flashinfer::PosEncodingMode::kRoPELlama, AttentionVariant>(
      params, /*tmp=*/nullptr, stream);
}

static bool all_finite(const std::vector<half>& values) {
  for (half value : values)
    if (!std::isfinite(__half2float(value))) return false;
  return true;
}

int main() {
  const size_t prompt_q_elements =
      size_t(kPromptLength) * kQueryHeads * kHeadDim;
  const size_t cache_elements =
      size_t(kCacheCapacity) * kKvHeads * kHeadDim;
  const size_t kv_row_elements = size_t(kKvHeads) * kHeadDim;
  const size_t decode_q_elements = size_t(kQueryHeads) * kHeadDim;

  std::vector<half> h_prompt_q(prompt_q_elements);
  std::vector<half> h_cache_k(cache_elements), h_cache_v(cache_elements);
  std::vector<half> h_decode_q(decode_q_elements);
  std::vector<half> h_prefill_o(prompt_q_elements), h_decode_o(decode_q_elements);
  std::mt19937 generator(1234);
  std::uniform_real_distribution<float> distribution(-0.5f, 0.5f);
  for (half& x : h_prompt_q) x = __float2half(distribution(generator));
  for (half& x : h_cache_k) x = __float2half(distribution(generator));
  for (half& x : h_cache_v) x = __float2half(distribution(generator));
  for (half& x : h_decode_q) x = __float2half(distribution(generator));

  half *d_prompt_q = nullptr, *d_decode_q = nullptr;
  half *d_cache_k = nullptr, *d_cache_v = nullptr;
  half *d_prefill_o = nullptr, *d_decode_o = nullptr;
  CUDA_CHECK(cudaMalloc(&d_prompt_q, prompt_q_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_decode_q, decode_q_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_cache_k, cache_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_cache_v, cache_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_prefill_o, prompt_q_elements * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_decode_o, decode_q_elements * sizeof(half)));
  CUDA_CHECK(cudaMemcpy(d_prompt_q, h_prompt_q.data(),
                        prompt_q_elements * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_decode_q, h_decode_q.data(),
                        decode_q_elements * sizeof(half), cudaMemcpyHostToDevice));

  // 1. The model writes prompt K/V projections into cache positions [0, 128).
  const size_t prompt_kv_elements = size_t(kPromptLength) * kv_row_elements;
  CUDA_CHECK(cudaMemcpy(d_cache_k, h_cache_k.data(),
                        prompt_kv_elements * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_cache_v, h_cache_v.data(),
                        prompt_kv_elements * sizeof(half), cudaMemcpyHostToDevice));

  // 2. Prefill all prompt queries against the prompt cache. Strides are in
  // elements. K remains unrotated because RoPE is fused by FlashInfer.
  PrefillParams prefill_params(
      d_prompt_q, d_cache_k, d_cache_v, /*custom_mask=*/nullptr, d_prefill_o,
      /*lse=*/nullptr, /*alibi_slopes=*/nullptr, kQueryHeads, kKvHeads,
      kPromptLength, kPromptLength, kQueryHeads * kHeadDim, kHeadDim,
      kKvHeads * kHeadDim, kHeadDim, kHeadDim, /*window_left=*/-1,
      /*logits_soft_cap=*/0.0f, 1.0f / std::sqrt(float(kHeadDim)),
      kRopeScale, kRopeTheta);
  CUDA_CHECK(prefill(prefill_params));
  CUDA_CHECK(cudaDeviceSynchronize());

  // 3. After projecting the next token, append its K/V at cache position 128.
  const size_t append_offset = size_t(kPromptLength) * kv_row_elements;
  CUDA_CHECK(cudaMemcpy(d_cache_k + append_offset,
                        h_cache_k.data() + append_offset,
                        kv_row_elements * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_cache_v + append_offset,
                        h_cache_v.data() + append_offset,
                        kv_row_elements * sizeof(half), cudaMemcpyHostToDevice));

  // 4. Decode one query against all 129 cached K/V positions. FlashInfer
  // infers the decode query's RoPE position as kv_len - 1.
  DecodeParams decode_params(
      d_decode_q, d_cache_k, d_cache_v, d_decode_o,
      /*alibi_slopes=*/nullptr, kPromptLength + 1, kQueryHeads, kKvHeads,
      flashinfer::QKVLayout::kNHD, kHeadDim, /*window_left=*/-1,
      /*logits_soft_cap=*/0.0f, 1.0f / std::sqrt(float(kHeadDim)),
      kRopeScale, kRopeTheta);
  CUDA_CHECK(decode(decode_params));
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaMemcpy(h_prefill_o.data(), d_prefill_o,
                        prompt_q_elements * sizeof(half), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_decode_o.data(), d_decode_o,
                        decode_q_elements * sizeof(half), cudaMemcpyDeviceToHost));
  const bool passed = all_finite(h_prefill_o) && all_finite(h_decode_o);

  std::printf("=== FlashInfer C++ prefill -> KV append -> decode ===\n");
  std::printf("GQA: Hq=%u Hkv=%u D=%u, fused Llama RoPE\n", kQueryHeads,
              kKvHeads, kHeadDim);
  std::printf("Prefill read %u cached tokens; decode read %u cached tokens\n",
              kPromptLength, kPromptLength + 1);
  std::printf("Cache stores %u K/V heads (not %u query heads)\n", kKvHeads,
              kQueryHeads);
  std::printf("Output finite check: %s\n", passed ? "PASS" : "FAIL");

  CUDA_CHECK(cudaFree(d_prompt_q));
  CUDA_CHECK(cudaFree(d_decode_q));
  CUDA_CHECK(cudaFree(d_cache_k));
  CUDA_CHECK(cudaFree(d_cache_v));
  CUDA_CHECK(cudaFree(d_prefill_o));
  CUDA_CHECK(cudaFree(d_decode_o));
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
