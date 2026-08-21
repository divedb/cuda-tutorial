# PTX `barrier.cta` example

`barrier{.cta}` synchronizes and communicates among threads in one cooperative
thread array (CUDA thread block). Every CTA instance owns 16 independent logical
barrier resources, numbered `0..15`; barrier state is never shared between CTAs.

[`barrier_demo.cu`](barrier_demo.cu) uses three resources:

- `barrier.cta.sync 0` is an uncounted, full-CTA barrier. All CTA threads publish
  to shared memory before the barrier and read a neighbor's value afterward.
- `barrier.cta.arrive 1, 64` and `barrier.cta.sync 1, 64` form a counted barrier
  for two warps. The producer warp arrives without blocking; the consumer warp
  waits before reading the producer's shared-memory values.
- `barrier.cta.red.popc.u32` uses resource 2 to synchronize the full CTA and
  return the number of participating threads whose predicate is true.

Build and run from the repository root:

```bash
make 09-barrier/barrier_demo
./bin/09-barrier/barrier_demo
```

Expected output includes:

```text
barrier.cta demo: PASSED
predicate reduction result: 64 of 128 threads
```

## All 16 resources at once

[`sixteen_barriers.cu`](sixteen_barriers.cu) launches one 1024-thread CTA and
divides its 32 warps into 16 producer/consumer pairs. Pair `n` communicates via
barrier resource `n`, so all resources `0..15` are active independently. Each
barrier expects 64 participants: 32 producer threads execute `arrive`, while 32
consumer threads execute `sync` and wait for the published shared-memory data.

Here the barrier id is supplied through a `.u32` register instead of being an
immediate constant:

```cpp
asm volatile("barrier.cta.arrive %0, 64;" : : "r"(barrier_id) : "memory");
asm volatile("barrier.cta.sync %0, 64;" : : "r"(barrier_id) : "memory");
```

Build and run it with:

```bash
make 09-barrier/sixteen_barriers
./bin/09-barrier/sixteen_barriers
```

## Rules worth remembering

- Operands `a`, `b`, and reduction destination `d` are `.u32`; predicate
  operands are `.pred`.
- Barrier id `a` may be an immediate or register value from 0 through 15.
- Omitting `b` makes all threads in the CTA participants. A supplied count must
  be a multiple of the warp size.
- `barrier{.cta}.arrive` always needs an explicit, non-zero thread count.
- A barrier phase completes only after its expected arrivals occur. Missing an
  arrival, arriving more than once, or reusing the same resource for overlapping
  phases can deadlock or produce undefined behavior.
- The counted example branches only on whole-warp boundaries. Partial-warp
  execution of these barrier instructions is not a portable synchronization
  pattern.

## Producer/consumer acknowledgement

[`producer_consumer.cu`](producer_consumer.cu) demonstrates safely reusing one
shared-memory buffer. A producer warp and consumer warp use two barrier resources
for a two-way handshake:

```text
producer                               consumer
--------                               --------
write shared buffer
arrive barrier 0 (data ready) -------> sync barrier 0
                                       read shared buffer
sync barrier 1 (buffer free) <-------- arrive barrier 1
overwrite shared buffer
```

Barrier 0 prevents the consumer from reading unpublished data. Barrier 1 prevents
the producer from overwriting data that is still being consumed. Both barriers
have 64 participants per phase: 32 arrivals from each warp.

```bash
make 09-barrier/producer_consumer
./bin/09-barrier/producer_consumer
```

## Fence-based publication

[`fence_demo.cu`](fence_demo.cu) contrasts a fence with a barrier. Each lane in
the producer warp writes one shared-memory payload, executes a CTA-scoped release
acquire-release fence, and publishes a relaxed flag store:

```ptx
fence.acq_rel.cta;
st.relaxed.cta.shared.u32 [flag], 1;
```

The corresponding consumer lane spins on an acquire load before reading the
payload:

```ptx
ld.acquire.cta.shared.u32 value, [flag];
```

The release/acquire relationship makes the payload write visible before the
consumer uses it. Unlike `barrier.cta.sync`, the fence does not wait for other
threads: every consumer proceeds independently when its own flag becomes ready.
The example uses `__syncthreads()` only once to initialize the flags safely.

```bash
make 09-barrier/fence_demo
./bin/09-barrier/fence_demo
```

## Barrier reductions

[`barrier_red.cu`](barrier_red.cu) demonstrates the three `barrier.cta.red`
collectives. Each instruction combines arrival, waiting, and predicate reduction:

```ptx
barrier.cta.red.popc.u32 count, 0, predicate;
barrier.cta.red.and.pred all,   1, predicate;
barrier.cta.red.or.pred  any,   2, predicate;
```

All 128 CTA threads participate because the optional count operand is omitted.
Once every thread arrives, every participant receives the same reduction result.
The demo expects `popc=32`, `and=1`, and `or=1`.

```bash
make 09-barrier/barrier_red
./bin/09-barrier/barrier_red
```
