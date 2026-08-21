# Thread-block clusters

Hopper adds a scheduling level between a CUDA block and the grid: a
**thread-block cluster**. Blocks in a cluster are guaranteed to run
concurrently within one GPU Processing Cluster (GPC). They can synchronize
with `cooperative_groups::cluster_group` and access distributed shared memory.

`cluster_sync.cu` uses the compile-time `__cluster_dims__(2,1,1)` launch
attribute. Each two-block cluster publishes two integers to global memory,
calls `cluster.sync()`, and then reads both values. The result demonstrates the
cluster-wide ordering guarantee; DSM itself is isolated in the next demo.

Build and run:

```bash
make 10-hopper/01-thread-block-clusters/cluster_sync
./bin/10-hopper/01-thread-block-clusters/cluster_sync
```

Expected final line: `cluster size=2, clusters=4: PASSED`.

All blocks must reach every `cluster.sync()`. Cluster size is limited by the
device, kernel resources, and launch configuration. Query
`cudaDevAttrMaxBlocksPerCluster` when selecting a size dynamically.
