// A5 puzzle: stream K/V and maintain online-softmax state. No S*S allocation.

__global__ void online_gqa_row(const float* q, const float* k, const float* v,
                               float* out, int query_heads, int kv_heads,
                               int sequence, int head_dim, bool causal) {
  const int query_position = blockIdx.x;
  const int query_head = blockIdx.y;
  const int batch = blockIdx.z;
  const int kv_head = _____;       // PUZZLE 1
  const int key_limit = _____;     // PUZZLE 2
  const size_t q_base = _____;     // PUZZLE 3
  const size_t kv_head_base = _____; // PUZZLE 4

  float output_fragment[MAX_DIMS_PER_THREAD] = {};
  float row_max = -INFINITY;
  float row_sum = 0.0f;
  for (int key_pos = 0; key_pos < key_limit; ++key_pos) {
    // PUZZLE 5: cooperative Q.K dot product and block reduction.
    const float score = _____ / sqrtf(float(head_dim));
    const float new_max = _____;  // PUZZLE 6
    const float alpha = row_sum == 0.0f ? 0.0f : _____;  // PUZZLE 7
    const float beta = _____;     // PUZZLE 8
    row_sum = _____;              // PUZZLE 9
    row_max = new_max;
    for (int d = threadIdx.x, slot = 0; d < head_dim;
         d += blockDim.x, ++slot)
      output_fragment[slot] = _____;  // PUZZLE 10: rescale old + beta*V
  }
  // PUZZLE 11: normalize fragments by row_sum and store O.
}

// Invariant to prove after each key:
// sum = Σ exp(score_i-max), out = Σ exp(score_i-max)*V_i.
