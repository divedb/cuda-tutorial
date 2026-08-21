// A9 puzzle: stage one KV tile for several query heads in the same GQA group.

template <int HEADS_PER_BLOCK>
__global__ void grouped_kv_reuse(/* Q,K,V,O and shape */) {
  const int query_tile = blockIdx.x;
  const int kv_head = blockIdx.y;
  const int batch = blockIdx.z;
  const int group_size = query_heads / kv_heads;
  const int first_query_head = _____;  // PUZZLE 1
  const int heads_this_block = _____;  // PUZZLE 2: min at group tail

  __shared__ float k_tile[2][BKV][D_PAD];
  __shared__ float v_tile[2][BKV][D_PAD];
  // PUZZLE 3: map warps to query heads and query rows. All participating query
  // heads must reference this block's kv_head.
  // PUZZLE 4: load each K/V tile once per block, not once per query head.
  // PUZZLE 5: maintain independent (max,sum,O) state per query head/row.
  // PUZZLE 6: avoid races when multiple head warps read shared K/V.
  // PUZZLE 7: guard group_size not divisible by HEADS_PER_BLOCK.
}

// Benchmark Hq=32 and Hkv=1,2,4,8,32. Plot K/V DRAM bytes versus Hkv. Tune
// HEADS_PER_BLOCK because more reuse also increases registers and reduces the
// number of independently schedulable blocks.
