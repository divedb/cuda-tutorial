// A7 puzzle: ping-pong K/V shared-memory tiles.

template <int BKV, int D>
__global__ void double_buffered_gqa(/* ... */) {
  __shared__ float k_stage[2][BKV][D];
  __shared__ float v_stage[2][BKV][D];

  // PUZZLE 1 (prologue): load KV tile zero into stage zero.
  _____;
  __syncthreads();

  const int tile_count = (sequence + BKV - 1) / BKV;
  for (int tile = 0; tile < tile_count; ++tile) {
    const int read_stage = _____;       // PUZZLE 2: tile parity
    const int write_stage = _____;      // PUZZLE 3: opposite stage
    if (tile + 1 < tile_count) {
      // PUZZLE 4: prefetch tile+1. With ordinary synchronous loads this code
      // does not truly overlap within one thread; arrange warp specialization
      // or use A8 cp.async before claiming overlap.
      _____;
    }
    // PUZZLE 5: place barriers so no warp reads an incomplete stage and no
    // producer overwrites a stage still consumed by another warp.
    _____;
    compute_online_tile(k_stage[read_stage], v_stage[read_stage], /* state */);
    _____;
  }
}

// Measure shared-memory occupancy before/after. Explain why correct ping-pong
// state alone is not proof that loads overlap computation.
