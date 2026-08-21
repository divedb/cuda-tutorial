#include <cooperative_groups.h>
#include <cstdio>
#include <vector>

#include "helpers.h"

namespace cg = cooperative_groups;

constexpr int kBlocksPerCluster = 4;
constexpr int kBinsPerBlock = 16;
constexpr int kBins = kBlocksPerCluster * kBinsPerBlock;

__global__ __cluster_dims__(kBlocksPerCluster, 1, 1)
void dsm_histogram(const int* input, int count, int* histogram) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cg::cluster_group cluster = cg::this_cluster();
    __shared__ int local_bins[kBinsPerBlock];
    for (int i = threadIdx.x; i < kBinsPerBlock; i += blockDim.x)
        local_bins[i] = 0;
    cluster.sync(); // every DSM segment must exist before remote access

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x) {
        const int value = input[i] & (kBins - 1);
        const int owner = value / kBinsPerBlock;
        int* remote_bins = cluster.map_shared_rank(local_bins, owner);
        atomicAdd(remote_bins + value % kBinsPerBlock, 1);
    }
    cluster.sync(); // no block may exit while peers still use its shared memory

    for (int i = threadIdx.x; i < kBinsPerBlock; i += blockDim.x)
        histogram[cluster.block_rank() * kBinsPerBlock + i] = local_bins[i];
#endif
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major < 9) {
        std::printf("SKIPPED: distributed shared memory requires compute capability 9.0\n");
        return 0;
    }
    constexpr int count = 1 << 16;
    std::vector<int> input(count), output(kBins);
    for (int i = 0; i < count; ++i) input[i] = i;
    int *d_input = nullptr, *d_output = nullptr;
    CUDA_CHECK(cudaMalloc(&d_input, count * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_output, kBins * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_input, input.data(), count * sizeof(int),
                          cudaMemcpyHostToDevice));
    dsm_histogram<<<kBlocksPerCluster, 128>>>(d_input, count, d_output);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(output.data(), d_output, kBins * sizeof(int),
                          cudaMemcpyDeviceToHost));
    bool passed = true;
    for (int value : output) passed &= value == count / kBins;
    std::printf("DSM histogram (%d bins): %s\n", kBins,
                passed ? "PASSED" : "FAILED");
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    return passed ? 0 : 1;
}
