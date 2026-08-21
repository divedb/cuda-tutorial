#include <cstdio>
#include "helpers.h"
#include "timing.h"

// 2D grid, 2D block kernel — each thread prints its coordinates
__global__ void hello_kernel() {
    printf("Hello from thread block (%d,%d) thread (%d,%d)\n",
           blockIdx.x, blockIdx.y, threadIdx.x, threadIdx.y);
}

int main() {
    int count = get_cuda_device_count();
    printf("Found %d CUDA device(s)\n\n", count);

    dim3 block_dim(4, 4);
    dim3 grid_dim(2, 2);

    printf("Launching 2D grid (%d x %d) with 2D block (%d x %d) = %d total threads\n",
           grid_dim.x, grid_dim.y, block_dim.x, block_dim.y,
           grid_dim.x * grid_dim.y * block_dim.x * block_dim.y);

    hello_kernel<<<grid_dim, block_dim>>>();
    CUDA_CHECK(cudaDeviceSynchronize());

    printf("\n");
    print_device_info(0);

    return 0;
}
