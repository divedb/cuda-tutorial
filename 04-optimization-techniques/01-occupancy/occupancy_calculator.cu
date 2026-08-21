#include "helpers.h"
#include "timing.h"

__global__ void vector_add(float* d_a, float* d_b, float* d_c, int n) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n) {
        d_c[idx] = d_a[idx] + d_b[idx];
    }
}

int main() {
    int N = 1 << 25;
    size_t bytes = N * sizeof(float);

    float *h_a, *h_b, *h_c;
    h_a = new float[N];
    h_b = new float[N];
    h_c = new float[N];

    for (int i = 0; i < N; i++) {
        h_a[i] = (float)i;
        h_b[i] = (float)(i * 2);
    }

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, bytes);
    cudaMalloc(&d_b, bytes);
    cudaMalloc(&d_c, bytes);

    cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice);

    int device_id = 0;
    cudaDeviceProp props;
    cudaGetDeviceProperties(&props, device_id);
    int sm_count = props.multiProcessorCount;
    int max_threads_per_sm = props.maxThreadsPerMultiProcessor;

    printf("=== Occupancy Calculator: Vector Add ===\n");
    printf("N = %d, SMs = %d, Max Threads/SM = %d\n\n", N, sm_count, max_threads_per_sm);
    printf("%10s | %15s | %10s | %15s\n", "BlockSize", "Occupancy", "Time (ms)", "BW (GB/s)");
    printf("%10s-+-%15s-+-%10s-+-%15s\n", "----------", "---------------", "----------", "---------------");

    int block_sizes[] = {64, 128, 256, 512, 1024};
    int num_sizes = 5;
    float best_time = 1e9f;
    int best_block_size = 0;

    for (int i = 0; i < num_sizes; i++) {
        int block_size = block_sizes[i];
        int grid_size = (N + block_size - 1) / block_size;

        int active_blocks;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, vector_add, block_size, 0);
        float occupancy = (float)(active_blocks * block_size) / max_threads_per_sm;
        if (occupancy > 1.0f) occupancy = 1.0f;

        GpuTimer timer;
        timer.start();
        vector_add<<<grid_size, block_size>>>(d_a, d_b, d_c, N);
        timer.stop();
        timer.sync();
        float ms = timer.elapsed_millis();

        float bw = (3.0f * bytes) / (ms / 1000.0f) / 1e9f;

        printf("%10d | %13.1f%% | %10.3f | %15.2f\n", block_size, occupancy * 100.0f, ms, bw);

        if (ms < best_time) {
            best_time = ms;
            best_block_size = block_size;
        }
    }

    printf("\n");
    printf("Recommended block size for vector_add: %d\n", best_block_size);
    printf("(Achieved lowest runtime: %.3f ms)\n", best_time);

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    delete[] h_a;
    delete[] h_b;
    delete[] h_c;

    return 0;
}
