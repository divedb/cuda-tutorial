// A3 puzzle: bound workspace with a fixed number of streams.

struct WorkspaceSlot {
  float* scores;       // S*S floats
  cudaStream_t stream;
  cudaEvent_t ready;   // recorded after PV has consumed scores
};

void gqa_streamed(/* Q,K,V,O, shape */, WorkspaceSlot* slots,
                  int stream_count) {
  for (int logical_head = 0; logical_head < batch * query_heads;
       ++logical_head) {
    const int slot_id = _____;  // PUZZLE 1: bounded round-robin mapping
    WorkspaceSlot& slot = slots[slot_id];
    const int b = _____;        // PUZZLE 2
    const int qh = _____;       // PUZZLE 3
    const int kvh = _____;      // PUZZLE 4: GQA mapping

    // PUZZLE 5: before overwriting slot.scores, establish that its previous PV
    // has completed. Use an event or ordered operations on the same stream.
    _____;

    // PUZZLE 6: add a cudaStream_t argument to all three launch helpers.
    launch_qk_transposed(/* offsets */, slot.scores, slot.stream);
    launch_softmax(slot.scores, /* shape */, slot.stream);
    launch_pv(slot.scores, /* offsets */, slot.stream);
    _____;  // PUZZLE 7: record slot.ready after the consumer
  }
  // PUZZLE 8: synchronize all slots before returning, or document asynchronous
  // API ownership and return an event to the caller.
}

// Lifetime puzzle: show why one score buffer is sufficient in the default
// stream, and why it prevents concurrency. Show workspace is
// stream_count*S*S*sizeof(float), independent of B*Hq.
