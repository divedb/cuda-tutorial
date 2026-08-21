/*
 * GQA puzzle: 自己动手填空实现 Grouped-Query Attention forward.
 *
 * 编译运行:
 *   make 13-attention/gqa_puzzle
 *   ./bin/13-attention/gqa_puzzle
 *   ./bin/13-attention/gqa_puzzle 2 8 2 128 64 1     # B Hq Hkv S D causal
 *
 * 玩法:
 *   搜索 "TODO" 关键字, 把每一处 _____ 或 /* ... *\/ 替换成正确代码.
 *   填完后跑 main, "Validation: PASS" 即正确.
 *   实在不会可以参考同目录 grouped_query_attention.cu.
 *
 * 整体思路 (重要!先想清楚再写代码):
 *   - 一个 block 算一个输出行  O[b, qh, qi, :]   (D 维向量)
 *   - grid = (sequence, query_heads, batch)
 *   - block 内 128 个线程沿 head_dim 方向切分协作
 *   - 沿 key 序列流式累加, 用 online softmax 避免 materialize S 矩阵
 *   - 输出维度一直留在寄存器里 (accumulator), 不要写回 global
 *
 * 9 个 TODO 的难度分布:
 *   TODO 1-3 : 索引 & 指针              (送分)
 *   TODO 4-5 : dot + reduce            (CUDA 基本功)
 *   TODO 6-8 : online softmax & 累加    (核心, 容易错)
 *   TODO 9   : 收尾归一化               (送分)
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

__global__ void gqa_puzzle_forward(const float *__restrict__ q,
                                   const float *__restrict__ k,
                                   const float *__restrict__ v,
                                   float *__restrict__ out, int query_heads,
                                   int kv_heads, int sequence, int head_dim,
                                   bool causal) {
  // ---------------------------------------------------------------------
  // STAGE 1: 这个 block 算哪个输出?
  // grid 配置为 (sequence, query_heads, batch), 自己想好谁对应谁.
  // ---------------------------------------------------------------------

  // === TODO 1: 从 blockIdx 里取出 query_pos / query_head / batch ===
  // 提示: grid.x = sequence, grid.y = query_heads, grid.z = batch
  const int query_pos = _____;   // 当前 query 在序列中的位置
  const int query_head = _____; // 当前 query head 索引
  const int batch = _____;      // 当前 batch
  const int tid = threadIdx.x;

  // ---------------------------------------------------------------------
  // STAGE 2: GQA 的核心 —— 把 query head 映射到它对应的 KV head.
  // 例如 Hq=8, Hkv=2 时, query_head 0..3 用 kv_head 0, 4..7 用 kv_head 1.
  // ---------------------------------------------------------------------

  // === TODO 2: 算出每组分多少个 query head, 以及当前 query_head 对应的 kv_head ===
  const int queries_per_kv = _____;          // 组大小
  const int kv_head        = _____;          // 当前 query_head 属于哪个 KV head

  // ---------------------------------------------------------------------
  // STAGE 3: 算 Q / K / V 的基址指针. 张量布局:
  //   Q  : [batch, query_heads, sequence, head_dim]
  //   K,V: [batch, kv_heads,   sequence, head_dim]
  // 注意 K/V 用的是 kv_heads 而不是 query_heads.
  // ---------------------------------------------------------------------

  const size_t q_base = ((size_t(batch) * query_heads + query_head) * sequence +
                         query_pos) *
                        head_dim;

  // === TODO 3: 算 KV head 这一段连续内存的起点 (覆盖整段 sequence) ===
  // 提示: 与 q_base 思路相同, 但用 kv_heads 和 kv_head, 且不需要再乘 query_pos
  const size_t kv_head_base = _____;

  // 每个 thread 持有的输出维数. D<=128 用 1 个, D=256 用 2 个.
  float accumulator[kMaxHeadDim / kThreads] = {0.0f, 0.0f};
  __shared__ float reduction[kThreads];
  __shared__ float softmax_scale;  // 上一轮的 rescale 因子 (exp(row_max_old - row_max_new))
  __shared__ float value_weight;   // 当前 key 的 softmax 权重

  float row_max = -INFINITY;  // 截止当前 key 的 score 最大值
  float row_sum = 0.0f;       // 截止当前 key 的 softmax 分母
  const float scale = rsqrtf(float(head_dim));

  // causal 时只能 attend 到 key_pos <= query_pos
  const int key_limit = causal ? query_pos + 1 : sequence;

  // ---------------------------------------------------------------------
  // STAGE 4: 主循环 —— 沿 key 序列流式累加.
  // 每轮做: (a) Q.K 求点积  (b) online softmax  (c) O += weight * V
  // ---------------------------------------------------------------------
  for (int key_pos = 0; key_pos < key_limit; ++key_pos) {
    const size_t kv_base = kv_head_base + size_t(key_pos) * head_dim;

    // (a) Q.K: 每个线程算自己负责的若干维度的 partial dot
    float partial_dot = 0.0f;

    // === TODO 4: 让每个线程沿 head_dim 方向跨步累加 ===
    // 提示: tid, tid + blockDim.x, tid + 2*blockDim.x, ... 直到 < head_dim
    //       partial_dot += q[?] * k[?];
    /* 你的代码 (大约 2 行): */


    // (b) reduce: 把 128 个 partial_dot 加起来得到完整的标量 score.
    // 经典树形归约: reduction[0..127] -> reduction[0].
    reduction[tid] = partial_dot;
    __syncthreads();

    // === TODO 5: 树形归约 ===
    // 提示: stride 从 blockDim.x/2 折半到 1, 每次 tid < stride 的线程
    //       执行 reduction[tid] += reduction[tid + stride];
    //       每轮之间记得 __syncthreads();
    /* 你的代码 (大约 5 行): */


    // (c) online softmax: 只有 thread 0 算标量更新, 然后通过 SMEM 广播给所有人.
    if (tid == 0) {
      const float score = reduction[0] * scale;

      // -----------------------------------------------------------------
      // STAGE 5: online softmax 的核心数学. 已知:
      //   row_max : 截止上一轮的 max(score)
      //   row_sum : 截止上一轮的 sum(exp(score - row_max))
      //   score   : 当前轮的 score
      //
      // 要把 row_max, row_sum 升级到包含当前轮, 同时算出两个广播量:
      //   softmax_scale : 旧累加器需要乘的修正因子
      //   value_weight  : 当前 key 的最终权重
      // -----------------------------------------------------------------

      // === TODO 6: 算新的 row_max ===
      const float new_max = _____;   // hint: fmaxf(row_max, score)

      // === TODO 7: 算把旧 row_sum 缩放到 new_max 基准下的因子 ===
      // hint: row_max 还是 -INFINITY 时 (第一轮) 旧贡献应该是 0,
      //       用 (row_sum == 0.0f ? 0.0f : ...) 处理这个边界.
      const float old_scale = _____;

      // === TODO 8: 当前 key 的权重, 以及新的 row_sum ===
      // weight = exp(score - new_max)
      // row_sum_new = row_sum_old * old_scale + weight
      const float weight = _____;
      row_sum = _____;
      row_max = new_max;

      // 广播给其他线程
      softmax_scale = old_scale;
      value_weight = weight;
      reduction[0] = row_sum;  // 顺便把 row_sum 存起来, 收尾要用
    }
    __syncthreads();  // 关键: 等 thread 0 把 softmax_scale/value_weight 写完

    // (d) 更新输出累加器: O = O * old_scale + weight * V_row
    //     每个 thread 更新自己负责的那几个 d.

    // === TODO 8b: 寄存器累加器更新 ===
    // 提示: 沿 d 跨步, 用 slot 索引 accumulator[]
    //       accumulator[slot] = accumulator[slot] * softmax_scale
    //                         + value_weight * v[kv_base + d];
    /* 你的代码 (大约 3 行): */

    __syncthreads();  // 下一轮 reduce 要复用 reduction[]
  }

  // ---------------------------------------------------------------------
  // STAGE 6: 收尾. 除以 row_sum 归一化, 写回 global memory.
  // 注意 reduction[0] 现在存的是最终 row_sum.
  // ---------------------------------------------------------------------

  // === TODO 9: 归一化并写回 out ===
  // 提示: 先算 inverse = 1.0f / reduction[0];
  //       再沿 d 跨步写 out[q_base + d] = accumulator[slot] * inverse;
  /* 你的代码 (大约 3 行): */
}

// =========================================================================
// 以下为 driver / reference / main, 全部完整, 不需要改. 跑通看到 PASS 即正确.
// =========================================================================

static void reference_gqa(const std::vector<float> &q,
                          const std::vector<float> &k,
                          const std::vector<float> &v,
                          std::vector<float> &out, int batch, int query_heads,
                          int kv_heads, int sequence, int head_dim,
                          bool causal) {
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
            const size_t v_index = kv_head_base + size_t(kj) * head_dim + d;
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

  const size_t q_elements = size_t(batch) * query_heads * sequence * head_dim;
  const size_t kv_elements = size_t(batch) * kv_heads * sequence * head_dim;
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
  gqa_puzzle_forward<<<grid, block>>>(d_q, d_k, d_v, d_out, query_heads,
                                      kv_heads, sequence, head_dim, causal);
  CUDA_CHECK_LAST();
  CUDA_CHECK(cudaDeviceSynchronize());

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

  std::printf("=== GQA puzzle ===\n");
  std::printf("B=%d Hq=%d Hkv=%d S=%d D=%d causal=%s (group size=%d)\n", batch,
              query_heads, kv_heads, sequence, head_dim, causal ? "yes" : "no",
              query_heads / kv_heads);
  std::printf("Validation: %s (max abs %.3e, max rel %.3e)\n",
              passed ? "PASS" : "FAIL", max_abs, max_rel);

  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_k));
  CUDA_CHECK(cudaFree(d_v));
  CUDA_CHECK(cudaFree(d_out));
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
