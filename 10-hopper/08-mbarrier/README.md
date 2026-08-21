# Asynchronous transaction barriers (`mbarrier`)

An `mbarrier` is a shared-memory barrier object manipulated by PTX
instructions. Unlike `__syncthreads()`, arrival and waiting are separate:
threads can announce arrival, perform independent work, and wait only when the
protected data is needed. Hopper additionally lets asynchronous TMA transfers
complete the transaction count of an `mbarrier`; that integration is shown in
`03-tma-copy`.

This example focuses on the barrier lifecycle itself:

1. Thread 0 initializes an aligned 64-bit shared barrier with 128 arrivals.
2. Every thread stores an input value and executes `mbarrier.arrive`.
3. Every thread polls `mbarrier.try_wait.parity` for phase parity 0.
4. The automatically re-armed barrier is reused for a second publication.
5. Threads wait for parity 1 and safely consume a neighbor's second-phase data.

Only the initial `__syncthreads()` is needed to publish the initialized barrier
object. Both data-exchange phases use raw `mbarrier` PTX.

Build and run:

```bash
make 10-hopper/08-mbarrier/mbarrier
./bin/10-hopper/08-mbarrier/mbarrier
```

Expected output:

```text
mbarrier (2 reusable phases): PASSED
```

The expected-arrival count is a contract. Each participating thread must
arrive exactly once in every phase. A missing arrival deadlocks waiters; an
extra arrival can advance the phase prematurely. The barrier must remain alive
in shared memory until all users and asynchronous transactions are finished.
