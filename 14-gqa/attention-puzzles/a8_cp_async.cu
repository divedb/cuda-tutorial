// A8 puzzle: replace K/V stage loads with Ampere cp.async operations.

__device__ __forceinline__ void copy_16_async(void* shared_dst,
                                              const void* global_src,
                                              int valid_bytes) {
#if __CUDA_ARCH__ >= 800
  const unsigned dst = _____;  // PUZZLE 1: __cvta_generic_to_shared
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :
               : "r"(dst), "l"(global_src), "r"(valid_bytes));
#else
  // PUZZLE 2: correct scalar zero-filled fallback for pre-Ampere builds.
#endif
}

void issue_kv_stage(/* stage, tile, tensor pointers, shape */) {
  // PUZZLE 3: map every thread to unique aligned float4 segments of K and V.
  // PUZZLE 4: valid_bytes must be one of 0,4,8,12,16 for boundary segments.
  copy_16_async(_____, _____, _____);
  copy_16_async(_____, _____, _____);
  asm volatile("cp.async.commit_group;");
}

// In the mainloop:
// PUZZLE 5: choose wait_group<N> based on the number of in-flight stages.
asm volatile("cp.async.wait_group _____;");
// PUZZLE 6: add the required block barrier after completion and before use.

// Inspect SASS for LDGSTS/cp.async. Test misaligned D: either provide a scalar
// tail or constrain/document alignment; never issue an invalid float4 access.
