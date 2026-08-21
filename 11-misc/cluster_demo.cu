#include "helpers.h"

__global__ __cluster_dims__(2, 1, 1) void cluster_sync_kernel(int* published,
                                                              int* result) {
  //   printf("Hello from cluster %d, block %d, thread %d\n", __clusterIdx,
  //          blockIdx.x, threadIdx.x);
  printf("Hello from block %d, thread %d\n", blockIdx.x, threadIdx.x);
}

int main() {
  int* d_published;
  int* d_result;
  cudaMalloc(&d_published, sizeof(int));
  cudaMalloc(&d_result, sizeof(int));

  cluster_sync_kernel<<<1, 1>>>(d_published, d_result);
  cudaDeviceSynchronize();

  cudaFree(d_published);
  cudaFree(d_result);

  return 0;
}