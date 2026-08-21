#ifndef COMMON_HELPERS_H
#define COMMON_HELPERS_H

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_CHECK(call)                                                    \
  do {                                                                      \
    cudaError_t err = call;                                                 \
    if (err != cudaSuccess) {                                               \
      fprintf(stderr, "CUDA Error at %s:%d - %s\n", __FILE__, __LINE__,     \
              cudaGetErrorString(err));                                     \
      exit(EXIT_FAILURE);                                                   \
    }                                                                       \
  } while (0)

#define CUDA_CHECK_LAST()                                                   \
  do {                                                                      \
    cudaError_t err = cudaGetLastError();                                   \
    if (err != cudaSuccess) {                                               \
      fprintf(stderr, "CUDA Last Error at %s:%d - %s\n", __FILE__,          \
              __LINE__, cudaGetErrorString(err));                           \
      exit(EXIT_FAILURE);                                                   \
    }                                                                       \
  } while (0)

static int get_cuda_device_count() {
  int count;
  CUDA_CHECK(cudaGetDeviceCount(&count));
  return count;
}

static void print_device_info(int device_id) {
  cudaDeviceProp props;
  CUDA_CHECK(cudaGetDeviceProperties(&props, device_id));

  printf("=== Device %d: %s ===\n", device_id, props.name);
  printf("  Compute Capability:      %d.%d\n", props.major, props.minor);
  printf("  SMs:                     %d\n", props.multiProcessorCount);
  printf("  Warp Size:               %d\n", props.warpSize);
  printf("  Max Threads per Block:   %d\n", props.maxThreadsPerBlock);
  printf("  Max Threads per SM:      %d\n", props.maxThreadsPerMultiProcessor);
  printf("  Max Block Dimensions:    %d x %d x %d\n",
         props.maxThreadsDim[0], props.maxThreadsDim[1], props.maxThreadsDim[2]);
  printf("  Max Grid Dimensions:     %d x %d x %d\n",
         props.maxGridSize[0], props.maxGridSize[1], props.maxGridSize[2]);
  printf("  Shared Mem per Block:    %zu bytes\n", props.sharedMemPerBlock);
  printf("  Shared Mem per SM:       %zu bytes\n", props.sharedMemPerMultiprocessor);
  printf("  Registers per Block:     %d\n", props.regsPerBlock);
  printf("  Registers per SM:        %d\n", props.regsPerMultiprocessor);
  printf("  Global Memory:           %.2f GB\n",
         props.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
  printf("  L2 Cache:                %d KB\n", props.l2CacheSize / 1024);
  printf("  Memory Clock Rate:       %d MHz\n", props.memoryClockRate / 1000);
  printf("  Memory Bus Width:        %d bits\n", props.memoryBusWidth);
  printf("  Memory Bandwidth:        %.2f GB/s\n",
         2.0 * props.memoryClockRate * (props.memoryBusWidth / 8) / 1e6);
  printf("  ECC Enabled:             %s\n", props.ECCEnabled ? "Yes" : "No");
  printf("  Async Engine Count:      %d\n", props.asyncEngineCount);
  printf("  Unified Addressing:      %s\n",
         props.unifiedAddressing ? "Yes" : "No");
  printf("  Managed Memory:          %s\n",
         props.managedMemory ? "Yes" : "No");
  printf("  Tensor Cores available:  %s\n",
         props.major >= 7 ? "Yes" : "No");
  printf("==============================\n");
}

static void check_last_error() { CUDA_CHECK_LAST(); }

static int get_sm_count(int device_id) {
  cudaDeviceProp props;
  CUDA_CHECK(cudaGetDeviceProperties(&props, device_id));
  return props.multiProcessorCount;
}

static int get_warp_size(int device_id) {
  cudaDeviceProp props;
  CUDA_CHECK(cudaGetDeviceProperties(&props, device_id));
  return props.warpSize;
}

static dim3 get_grid_size(int n, int block_size) {
  return dim3((n + block_size - 1) / block_size);
}

static dim3 get_grid_size_2d(int width, int height, dim3 block_dim) {
  return dim3((width + block_dim.x - 1) / block_dim.x,
              (height + block_dim.y - 1) / block_dim.y);
}

#endif
