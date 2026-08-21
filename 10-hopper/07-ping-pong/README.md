# Ping-pong warp-group pipeline

High-performance Hopper kernels commonly use **warp-group specialization**.
One warp group acts as a producer, while two consumer warp groups alternate
between two shared-memory stages. CUTLASS calls this family of schedules
ping-pong, but the scheduling pattern does not depend on CUTLASS.

This demo launches one 384-thread CTA containing three 128-thread warp groups:

```text
producer WG     slot 0 -> consumer WG 0 -> slot 0 becomes free
            \-> slot 1 -> consumer WG 1 -> slot 1 becomes free
```

The producer fills stages in order. Even stages belong to consumer 0 and odd
stages to consumer 1. Per-slot state transfers ownership between producer and
consumer; distinct 128-participant named barriers ensure every member of a
warp group has finished before its leader publishes the transition.

The copy and arithmetic are deliberately simple. In a tuned Hopper GEMM, the
same ownership protocol surrounds TMA loads from the producer and asynchronous
WGMMA operations from the consumers. Those instructions are demonstrated
individually in `03-tma-copy` and `04-wgmma`.

Build and run:

```bash
make 10-hopper/07-ping-pong/ping_pong
./bin/10-hopper/07-ping-pong/ping_pong
```

Expected output:

```text
ping-pong pipeline (16 stages, 2 consumers): PASSED
```

Every participant must execute its warp-group barrier. The producer must not
overwrite a slot until its consumer releases it, and a consumer must not read
a slot until the producer publishes it. Violating any of these rules creates a
race or deadlock.
