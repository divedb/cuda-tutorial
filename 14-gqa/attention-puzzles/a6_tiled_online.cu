// A6 puzzle: FlashAttention-style tiled online softmax.

template <int BQ, int BKV, int D>
__global__ void tiled_online_gqa(/* Q,K,V,O and shape */) {
  __shared__ float q_tile[BQ][D];
  __shared__ float k_tile[BKV][D];
  __shared__ float v_tile[BKV][D];
  float row_max[ROWS_PER_THREAD];
  float row_sum[ROWS_PER_THREAD];
  float out_fragment[ROWS_PER_THREAD][DIMS_PER_THREAD] = {};

  // PUZZLE 1: map blockIdx to (batch, query_head, query tile), then map the
  // query head to its KV head.
  // PUZZLE 2: cooperatively load Q once and zero-fill partial rows/D.
  for (int kv_start = 0; kv_start < sequence; kv_start += BKV) {
    // PUZZLE 3: cooperatively load zero-filled K and V tiles.
    __syncthreads();
    // PUZZLE 4: compute the BQ*BKV score tile in registers.
    // PUZZLE 5: set invalid/causally masked scores to -INFINITY.
    // PUZZLE 6: find each row's tile_max, then:
    const float new_max = fmaxf(row_max[row], tile_max);
    const float old_scale = _____;  // exp(old_max-new_max), first-tile safe
    const float tile_scale = _____; // exp(score-new_max)
    row_sum[row] = _____;            // rescaled old sum + tile sum
    out_fragment[row][slot] = _____; // rescaled old O + tile P*V
    row_max[row] = new_max;
    __syncthreads();
  }
  // PUZZLE 7: divide every output fragment by its row_sum and guard stores.
}

// Boundary suite: (S,D)=(1,1),(37,29),(65,64),(127,80). No global S*S buffer
// is allowed. Prove the online invariant across tile boundaries.
