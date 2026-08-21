#include <cstdio>
#include <vector>

#include "helpers.h"

// noinline keeps a distinct function in PTX/SASS, making inspection easier.
__global__ __noinline__ void syncthreads_kernel(const int* input, int* output) {
    __shared__ int values[128];
    const int rank = threadIdx.x;
    values[rank] = input[rank];

    // Inspect this line's lowering with inspect.sh.
    __syncthreads();

    output[rank] = values[(rank + 1) & 127];
}

int main() {
    constexpr int count = 128;
    std::vector<int> input(count), output(count);
    for (int i = 0; i < count; ++i) input[i] = i * 3 + 1;

    int *d_input = nullptr, *d_output = nullptr;
    CUDA_CHECK(cudaMalloc(&d_input, count * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_output, count * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_input, input.data(), count * sizeof(int),
                          cudaMemcpyHostToDevice));
    syncthreads_kernel<<<1, count>>>(d_input, d_output);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(output.data(), d_output, count * sizeof(int),
                          cudaMemcpyDeviceToHost));

    bool passed = true;
    for (int i = 0; i < count; ++i)
        passed &= output[i] == input[(i + 1) & 127];
    std::printf("__syncthreads correctness: %s\n",
                passed ? "PASSED" : "FAILED");
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    return passed ? 0 : 1;
}
