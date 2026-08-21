# GQA Optimization Challenge: GEMMs to Fused Attention

The starting point is `gqa_v3_gemm_attention.cu`. It implements real grouped-
query attention with two register-tiled GEMMs per query head:

```text
scores = Q K^T / sqrt(D)
P      = softmax(scores + causal_mask)
O      = P V
```

Tensor layout is fixed throughout the challenge:

```text
Q: [B, Hq,  S, D]
K: [B, Hkv, S, D]
V: [B, Hkv, S, D]
O: [B, Hq,  S, D]
kv_head(qh) = qh / (Hq / Hkv)
```

Each version should preserve this CLI:

```bash
./bin/14-gqa/<target> B Hq Hkv S D causal
```

Use awkward shapes while solving puzzles. `S=37, D=29` catches boundary bugs
that `S=128, D=64` hides.

## Progression overview

| Version | Main change | Bottleneck addressed | New concept |
|---|---|---|---|
| A0 | Existing two-GEMM baseline | Establish correctness and profile | Materialized attention, GQA head mapping |
| A1 | Batched 3-D GEMM launches | `2 * B * Hq` tiny kernel launches | Head/batch mapping in `blockIdx.z` |
| A2 | Fused scale, mask, softmax | Separate passes and excessive synchronization | Warp reductions and masked row softmax |
| A3 | Reuse one score buffer per active head | `B * Hq * S^2` workspace footprint | Streams, lifetime analysis, launch ordering |
| A4 | Fuse softmax with `P V` | Write/read of the full probability matrix | Producer-consumer fusion, shared probabilities |
| A5 | Query-row streaming with online softmax | Full `S^2` score materialization | Numerically stable online softmax |
| A6 | Tiled online attention | Repeated K/V loads and weak locality | FlashAttention-style Q/K/V tiles |
| A7 | Double-buffer K/V tiles | Serialized global-memory load and compute | Pipeline prologue/steady state/epilogue |
| A8 | `cp.async` K/V staging | Load latency and register-mediated copies | Asynchronous copy groups |
| A9 | GQA-aware KV reuse | Same KV tile loaded independently by grouped Q heads | Cross-query-head reuse and block clustering |

Do not start with Tensor Cores. First eliminate avoidable launches and quadratic
traffic. Tensor Core fragments are most useful after the dataflow is correct.

---

## A0 — Profile the materialized two-GEMM baseline

Source: `gqa_v3_gemm_attention.cu`

Goal: understand where time and memory go before changing the implementation.
The baseline launches `QK^T`, softmax, and `PV` separately for every query head
and allocates `B * Hq * S * S` floats of workspace.

### Puzzles

1. For `B=2, Hq=8, S=128`, calculate the exact number of kernel launches.
2. Calculate workspace bytes for `S={128,512,2048,8192}`.
3. In Nsight Systems, determine whether launch gaps or kernels dominate for
   `S=37` and `S=1024`.
4. In Nsight Compute, compare bytes transferred by `QK^T`, softmax, and `PV`.

### Acceptance tests

```bash
./bin/14-gqa/gqa_v3_gemm_attention 1 8 2 37 29 0
./bin/14-gqa/gqa_v3_gemm_attention 1 8 2 37 29 1
./bin/14-gqa/gqa_v3_gemm_attention 2 8 1 64 32 1
./bin/14-gqa/gqa_v3_gemm_attention 2 8 8 64 32 1
```

All must pass. The last two cases exercise MQA and MHA endpoints.

---

## A1 — Batch heads into the GEMM grid

Suggested source: `gqa_attn_v1_batched.cu`

Goal: replace the host loops with three total launches: batched `QK^T`, batched
softmax, and batched `PV`.

Bottleneck: launch latency is significant for short sequences and many heads.

### Kernel puzzles

```cpp
const int logical_head = blockIdx.z;
const int batch = /* PUZZLE 1 */;
const int query_head = /* PUZZLE 2 */;
const int group_size = query_heads / kv_heads;
const int kv_head = /* PUZZLE 3 */;

const size_t q_offset = /* PUZZLE 4: [B,Hq,S,D] */;
const size_t kv_offset = /* PUZZLE 5: [B,Hkv,S,D] */;
const size_t score_offset = /* PUZZLE 6: [B,Hq,S,S] */;
```

Then answer: why is `grid.z = B * Hq` safe only while it fits the device's
z-dimension grid limit? Design a flattened fallback using `blockIdx.x` if it
does not.

### Success criterion

- Exactly three attention kernels appear in Nsight Systems.
- Same numerical tolerance as A0.
- Faster than A0 for `B=2, Hq=32, S=64, D=64`.

---

## A2 — Build a warp-per-row softmax

Suggested source: `gqa_attn_v2_warp_softmax.cu`

Goal: map one warp to one score row. Remove block-wide reduction storage and
most `__syncthreads()` calls.

Bottleneck: A0 assigns a 256-thread block to every row even when `S` is small,
and performs two shared-memory tree reductions.

### Kernel puzzles

```cpp
const int lane = threadIdx.x & 31;
const int warp = threadIdx.x >> 5;
const int row = blockIdx.x * WARPS_PER_BLOCK + warp;

float maximum = local_max;
for (int offset = 16; offset > 0; offset >>= 1)
  maximum = /* PUZZLE 1: warp max reduction */;

float denominator = local_sum;
for (int offset = 16; offset > 0; offset >>= 1)
  denominator = /* PUZZLE 2: warp sum reduction */;
```

Additional puzzles:

1. Broadcast lane zero's final result with `__shfl_sync`.
2. Ensure masked causal elements become exactly zero.
3. Explain why all lanes must use the same active mask in shuffle operations.
4. Handle `S < 32`, `S % 32 != 0`, and `S > 32`.

### Success criterion

- Pass `S={1,17,31,32,33,127}` in causal and non-causal modes.
- No block-wide barrier appears inside either reduction.

---

## A3 — Reduce workspace with streams

Suggested source: `gqa_attn_v3_streamed_workspace.cu`

Goal: reduce workspace from `B * Hq * S^2` to `active_heads * S^2`, eventually
to one or two score matrices.

Bottleneck: quadratic workspace can exceed GPU memory long before computation
becomes impractical.

### Host-side puzzles

1. Allocate one score matrix per CUDA stream.
2. Assign logical head `h` to `stream[h % stream_count]`.
3. Record an event after `PV` and wait before reusing that stream's workspace.
4. Make every GEMM and softmax launch accept an explicit stream.
5. Explain why merely launching operations into the default stream makes a
   single shared score buffer correct but prevents overlap.

### Success criterion

- Workspace is independent of `B * Hq` when `stream_count` is fixed.
- Compute Sanitizer reports no races.
- Results remain deterministic across repeated runs.

---

## A4 — Fuse softmax and `PV`

Suggested source: `gqa_attn_v4_fused_softmax_pv.cu`

Goal: consume each normalized score row directly while accumulating its output
row, avoiding a global write/read round-trip for probabilities.

Bottleneck: A0 writes `S^2` probabilities and immediately rereads them.

### Dataflow puzzles

1. Assign a block to one `(batch, query_head, query_position)` output row.
2. Reduce the row maximum and denominator.
3. Keep a `D`-dimensional output fragment in per-thread registers.
4. For each key position, accumulate:

```cpp
accumulator[slot] += /* PUZZLE: normalized weight */ *
                     v[kv_base + key_pos * D + dimension];
```

5. Decide whether scores should live in global memory, shared memory, or be
   recomputed. Quantify the tradeoff rather than guessing.

### Success criterion

- No global probability tensor exists.
- Workspace is at most `B * Hq * S^2` scores and preferably `S^2` per stream.
- Global-memory bytes are lower than A2 according to Nsight Compute.

---

## A5 — Online-softmax row streaming

Suggested source: `gqa_attn_v5_online.cu`

Goal: eliminate the score matrix completely. Stream keys and values through
each query row while retaining only `(row_max, row_sum, output_fragment)`.

Bottleneck: quadratic score storage and the separation between attention
stages.

For a new score `x`, update:

```text
m_new = max(m_old, x)
alpha = exp(m_old - m_new)
beta  = exp(x - m_new)
l_new = alpha * l_old + beta
o_new = alpha * o_old + beta * v
```

### Math puzzles

```cpp
const float new_max = /* PUZZLE 1 */;
const float alpha = row_sum == 0 ? 0 : /* PUZZLE 2 */;
const float beta = /* PUZZLE 3 */;
row_sum = /* PUZZLE 4 */;
accumulator[slot] = /* PUZZLE 5 */;
```

Then normalize once at the end. Explain why `row_max=-INFINITY` needs special
handling and why causal mode changes the key loop limit rather than writing
`-INFINITY` scores.

### Success criterion

- Attention workspace becomes O(1) per output row.
- Pass a stress input whose raw dot products overflow naive `exp(score)`.
- Compare against A0 using absolute error, not only relative error near zero.

---

## A6 — Tiled online attention

Suggested source: `gqa_attn_v6_tiled_online.cu`

Goal: process blocks of `BQ` query rows and `BK` key/value rows together.

Bottleneck: A5 reloads the same K/V rows independently for neighboring query
rows, so it removes workspace but leaves substantial global-memory redundancy.

### Tiling puzzles

1. Cooperatively load `Q[BQ,D]` and `K[BK,D]` into shared memory.
2. Compute a `BQ x BK` score tile with register accumulators.
3. Maintain one running maximum and denominator per query row.
4. Correctly rescale the old output accumulator when a new tile maximum wins.
5. Apply a causal mask inside diagonal tiles without divergent early return.
6. Load `V[BK,D]` and update the output tile.

### Invariant puzzle

After every processed KV tile, prove that for each query row:

```text
row_sum = sum(exp(score_i - row_max))
output  = sum(exp(score_i - row_max) * V_i)
```

over exactly the keys processed so far.

### Success criterion

- No `S x S` global allocation or write.
- K/V global-load bytes decrease relative to A5.
- Correct for the final partial query, key, and head-dimension tiles.

---

## A7 — Double-buffer K/V tiles

Suggested source: `gqa_attn_v7_double_buffer.cu`

Goal: overlap preparation of KV tile `t+1` with computation on tile `t`.

Bottleneck: tiled attention alternates between a pure load phase and a pure
compute phase.

### Pipeline puzzles

```cpp
int read_stage = /* PUZZLE 1: tile parity */;
int write_stage = /* PUZZLE 2: opposite stage */;
```

1. Write the pipeline prologue that loads tile zero.
2. Ensure no thread overwrites a stage still read by another warp.
3. Handle the epilogue without loading beyond the final tile.
4. Measure whether doubled shared memory reduces occupancy enough to lose the
   expected gain.

---

## A8 — Replace staged loads with `cp.async`

Suggested source: `gqa_attn_v8_cp_async.cu`

Goal: use 16-byte asynchronous global-to-shared copies for aligned K/V tiles.

Bottleneck: ordinary loads use registers as an intermediate and provide weak
latency overlap.

### Synchronization puzzles

1. Map each thread to a unique aligned 16-byte segment.
2. Supply valid-byte counts for partial tiles so invalid bytes become zero.
3. Place `cp.async.commit_group` after issuing a stage.
4. Place `cp.async.wait_group<N>` early enough for correctness but late enough
   to overlap useful math.
5. Explain why `wait_group` does not replace `__syncthreads()`—completion and
   inter-thread visibility are distinct requirements.

### Success criterion

- Compute Sanitizer reports no invalid or race accesses.
- SASS contains asynchronous-copy instructions.
- Profile eligible warps and long-scoreboard stalls before and after.

---

## A9 — Reuse K/V across grouped query heads

Suggested source: `gqa_attn_v9_group_reuse.cu`

Goal: make GQA materially different from running independent MHA heads. Query
heads in one group should share staged K/V tiles.

Bottleneck: A6–A8 map each query head independently even though all heads in a
GQA group reference the same KV head.

### Mapping puzzles

1. Assign a block or cluster to `(batch, kv_head, query_tile)`.
2. Derive the query-head interval:

```cpp
const int first_q_head = /* PUZZLE 1 */;
const int last_q_head = /* PUZZLE 2 */;
```

3. Load a K/V tile once and compute several query heads against it.
4. Choose how many query heads to process simultaneously without spilling
   registers or exceeding shared-memory capacity.
5. Compare ordinary block-local reuse with SM90 thread-block clusters and
   distributed shared memory. Keep a portable fallback.

### Success criterion

- K/V bytes do not scale linearly with `Hq` when `Hkv` remains fixed.
- Benchmark `Hq=32` with `Hkv={1,2,4,8,32}`.
- Explain why the best mapping changes as group size changes.

---

## Benchmark protocol

Use release builds and test both correctness and performance:

```bash
make <target>
./bin/14-gqa/<target> 1 8 2 37 29 1
./bin/14-gqa/<target> 2 32 4 512 64 1
ncu --set full -o build/<target>_B2_H32_HKV4_S512_D64 \
  ./bin/14-gqa/<target> 2 32 4 512 64 1
```

Record this table for every completed stage:

| Version | Time | Workspace | Kernels | DRAM bytes | Registers | SMEM | Occupancy | Max abs error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 | | | | | | | | |
| A1 | | | | | | | | |
| A2 | | | | | | | | |
| A3 | | | | | | | | |
| A4 | | | | | | | | |
| A5 | | | | | | | | |
| A6 | | | | | | | | |
| A7 | | | | | | | | |
| A8 | | | | | | | | |
| A9 | | | | | | | | |

## Rules of the challenge

1. Never accept a speedup until the awkward-shape tests pass.
2. Introduce one major optimization per version.
3. Keep the previous version unchanged for comparison.
4. Report workspace as well as time; attention can trade one for the other.
5. Use kernel duration from profiling, not event timing distorted by profiler
   replay passes.
6. Write down the expected profiler-counter change before measuring it.
7. If a version is slower, explain the limiting resource and keep the result.
   A failed hypothesis is still a useful optimization lesson.
