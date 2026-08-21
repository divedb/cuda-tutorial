// A4 puzzle: consume one score row and V to produce one output row, without
// writing normalized probabilities back to global memory.

__global__ void fused_softmax_pv(const float* scores, const float* v,
                                 float* out, int query_heads, int kv_heads,
                                 int sequence, int head_dim, bool causal) {
  const int query_position = blockIdx.x;
  const int query_head = blockIdx.y;
  const int batch = blockIdx.z;
  const int kv_head = _____;  // PUZZLE 1
  const int key_limit = causal ? _____ : sequence;  // PUZZLE 2
  const size_t score_base = _____;  // PUZZLE 3: [B,Hq,S,S] row
  const size_t value_base = _____;  // PUZZLE 4: [B,Hkv,S,D] head
  const size_t output_base = _____; // PUZZLE 5: [B,Hq,S,D] row

  // PUZZLE 6: cooperatively find max(scores[row,:] / sqrt(D)).
  const float maximum = _____;
  // PUZZLE 7: cooperatively find the exponential sum.
  const float denominator = _____;

  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    float accumulator = 0.0f;
    for (int key = 0; key < key_limit; ++key) {
      const float weight = _____;  // PUZZLE 8: normalized stable softmax
      accumulator = fmaf(weight, _____, accumulator);  // PUZZLE 9: V index
    }
    out[output_base + d] = accumulator;
  }
}

// Remove the separate softmax and PV launches. The remaining global scores are
// raw QK^T values. Confirm no normalized S*S tensor is written.
