#include "helpers.h"
#include "timing.h"

#include <cstdint>

constexpr int W = 1024;
constexpr int H = 1024;
constexpr int BINS = 256;
constexpr int BLOCK = 256;

// Naive histogram using shared memory atomics. 256 bins in shared memory
// means every 32nd bin maps to the same bank => maximum bank conflicts.
__global__ void histogram_basic(const uint32_t* __restrict__ data,
                                unsigned int* __restrict__ out, int n) {
    __shared__ unsigned int bins[BINS];
    if (threadIdx.x < BINS) bins[threadIdx.x] = 0;
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = idx; i < n; i += gridDim.x * blockDim.x) {
        int bin = data[i] & 0xFF;
        atomicAdd(&bins[bin], 1u);
    }
    __syncthreads();

    if (threadIdx.x < BINS) atomicAdd(&out[threadIdx.x], bins[threadIdx.x]);
}

// Padded shared memory: access pattern shifts so that threads in a warp
// that would collide on the same bank hit different banks.
__global__ void histogram_padded(const uint32_t* __restrict__ data,
                                 unsigned int* __restrict__ out, int n) {
    __shared__ unsigned int bins[BINS + 1];
    if (threadIdx.x < BINS + 1) bins[threadIdx.x] = 0;
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = idx; i < n; i += gridDim.x * blockDim.x) {
        int bin = data[i] & 0xFF;
        atomicAdd(&bins[bin], 1u);
    }
    __syncthreads();

    if (threadIdx.x < BINS) atomicAdd(&out[threadIdx.x], bins[threadIdx.x]);
}

// Conflict-free: each thread accumulates into local (private) bins,
// then a single flush step merges to global memory.  No shared-memory
// atomics are used during the accumulation phase.
__global__ void histogram_conflict_free(const uint32_t* __restrict__ data,
                                        unsigned int* __restrict__ out, int n) {
    unsigned int local[BINS];
    for (int b = 0; b < BINS; ++b) local[b] = 0;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = idx; i < n; i += gridDim.x * blockDim.x) {
        int bin = data[i] & 0xFF;
        ++local[bin];
    }

    for (int b = 0; b < BINS; ++b) {
        if (local[b]) atomicAdd(&out[b], local[b]);
    }
}

int main() {
    print_device_info(0);

    int n = W * H;

    uint32_t* h_data = new uint32_t[n];
    srand(42);
    for (int i = 0; i < n; ++i) h_data[i] = (uint32_t)rand();

    uint32_t *d_data;
    unsigned int *d_out, *h_out;
    cudaMalloc(&d_data, n * sizeof(uint32_t));
    cudaMalloc(&d_out, BINS * sizeof(unsigned int));
    cudaMemcpy(d_data, h_data, n * sizeof(uint32_t), cudaMemcpyHostToDevice);

    // Reference: CPU histogram
    unsigned int ref[BINS] = {0};
    for (int i = 0; i < n; ++i) ++ref[h_data[i] & 0xFF];

    int blocks = (n + BLOCK - 1) / BLOCK;

    struct { const char* name; void (*kernel)(const uint32_t*, unsigned int*, int); } kernels[] = {
        {"histogram_basic",        histogram_basic},
        {"histogram_padded",       histogram_padded},
        {"histogram_conflict_free", histogram_conflict_free},
    };

    printf("\n=== Shared Memory Bank Conflicts: Histogram (%dx%d, %d bins) ===\n",
           W, H, BINS);
    printf("%-24s %-12s %-12s %s\n", "Kernel", "Time (ms)", "Speedup", "Correct?");
    printf("--------------------------------------------------------------\n");

    double base = 0.0;
    for (auto& k : kernels) {
        cudaMemset(d_out, 0, BINS * sizeof(unsigned int));
        GpuTimer t;
        t.start();
        k.kernel<<<blocks, BLOCK>>>(d_data, d_out, n);
        t.stop();
        t.sync();
        float ms = t.elapsed_millis();

        h_out = new unsigned int[BINS];
        cudaMemcpy(h_out, d_out, BINS * sizeof(unsigned int), cudaMemcpyDeviceToHost);
        bool correct = true;
        for (int b = 0; b < BINS; ++b) {
            if (h_out[b] != ref[b]) { correct = false; break; }
        }
        delete[] h_out;

        if (base == 0.0) base = ms;
        printf("%-24s %-12.3f %-12.2f %s\n", k.name, ms, base / ms,
               correct ? "OK" : "FAIL");
    }

    cudaFree(d_data);
    cudaFree(d_out);
    delete[] h_data;
    return 0;
}
