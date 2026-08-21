# Distributed shared memory

Within a Hopper thread-block cluster, every block's shared-memory segment is
addressable by every other block. This combined address space is called
**distributed shared memory (DSM)**. Access is still physically remote, so it
is slower than local shared memory but can avoid a global-memory round trip.

This demo builds a 64-bin histogram from four blocks. Each block owns 16 bins.
`cluster.map_shared_rank()` turns the address of a local shared array into an
address in the owning peer block; an atomic increment then updates that remote
bin. Two cluster barriers protect the lifetime of all shared-memory segments.

```bash
make 10-hopper/02-distributed-shared-memory/dsm_histogram
./bin/10-hopper/02-distributed-shared-memory/dsm_histogram
```

Expected output: `DSM histogram (64 bins): PASSED`.

The grid is exactly one cluster so this example can route a bin directly by
rank. A production histogram would assign a separate 64-bin DSM histogram to
each cluster and merge the per-cluster results afterward.
