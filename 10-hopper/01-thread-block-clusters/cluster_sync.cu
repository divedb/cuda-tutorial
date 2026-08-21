#include <cooperative_groups.h>
#include <cstdio>
#include <vector>

#include "helpers.h"

namespace cg = cooperative_groups;

// Two blocks form one cluster. Each block publishes a value, the cluster
// barrier makes all publications visible, and both blocks consume the pair.
__global__ __cluster_dims__(2, 1, 1)
void cluster_sync_kernel(int* published, int* result) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cg::cluster_group cluster = cg::this_cluster();
    const int cluster_id = blockIdx.x / cluster.dim_blocks().x;
    const int rank = cluster.block_rank();

    if (threadIdx.x == 0) published[cluster_id * 2 + rank] = 10 + rank;
    cluster.sync();

    if (threadIdx.x == 0) {
        result[cluster_id * 2 + rank] =
            published[cluster_id * 2] + published[cluster_id * 2 + 1];
    }
#endif
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major < 9) {
        std::printf("SKIPPED: thread-block clusters require compute capability 9.0\n");
        return 0;
    }

    constexpr int clusters = 4;
    constexpr int blocks = clusters * 2;
    int *published = nullptr, *result = nullptr;
    CUDA_CHECK(cudaMalloc(&published, blocks * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&result, blocks * sizeof(int)));
    CUDA_CHECK(cudaMemset(published, 0, blocks * sizeof(int)));
    CUDA_CHECK(cudaMemset(result, 0, blocks * sizeof(int)));

    cluster_sync_kernel<<<blocks, 32>>>(published, result);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int> host(blocks);
    CUDA_CHECK(cudaMemcpy(host.data(), result, blocks * sizeof(int),
                          cudaMemcpyDeviceToHost));
    bool passed = true;
    for (int value : host) passed &= value == 21;
    std::printf("cluster size=2, clusters=%d: %s\n", clusters,
                passed ? "PASSED" : "FAILED");
    CUDA_CHECK(cudaFree(published));
    CUDA_CHECK(cudaFree(result));
    return passed ? 0 : 1;
}
