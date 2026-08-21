#include "helpers.h"
#include "timing.h"

// Coalesced writes are just as important as coalesced reads.

constexpr int WIDTH = 4096;
constexpr int HEIGHT = 4096;
constexpr int TILE = 32;

// Naive transpose: coalesced row-major reads, strided column-major writes.
__global__ void transpose_coalesced(const float* __restrict__ in, float* __restrict__ out,
                                    int w, int h) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col < w && row < h) {
        out[col * h + row] = in[row * w + col];
    }
}

// Strided transpose: strided column-major reads, coalesced row-major writes.
__global__ void transpose_strided(const float* __restrict__ in, float* __restrict__ out,
                                  int w, int h) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col < w && row < h) {
        out[row * h + col] = in[col * w + row];
    }
}

// Shared memory tiling: coalesced reads AND coalesced writes via shared memory.
__global__ void transpose_shared(const float* __restrict__ in, float* __restrict__ out,
                                 int w, int h) {
    __shared__ float tile[TILE][TILE + 1];  // pad to avoid bank conflicts
    int col = blockIdx.x * TILE + threadIdx.x;
    int row = blockIdx.y * TILE + threadIdx.y;
    if (col < w && row < h) {
        tile[threadIdx.y][threadIdx.x] = in[row * w + col];
    }
    __syncthreads();
    int tcol = blockIdx.y * TILE + threadIdx.x;
    int trow = blockIdx.x * TILE + threadIdx.y;
    if (tcol < h && trow < w) {
        out[trow * h + tcol] = tile[threadIdx.x][threadIdx.y];
    }
}

bool verify(const float* h_orig, const float* h_result, int w, int h) {
    for (int r = 0; r < h; ++r) {
        for (int c = 0; c < w; ++c) {
            if (h_result[c * h + r] != h_orig[r * w + c]) return false;
        }
    }
    return true;
}

int main() {
    print_device_info(0);

    int size = WIDTH * HEIGHT;
    float* h_in = new float[size];
    for (int i = 0; i < size; ++i) h_in[i] = (float)(i % 1000);

    float *d_in, *d_out;
    cudaMalloc(&d_in, size * sizeof(float));
    cudaMalloc(&d_out, size * sizeof(float));
    cudaMemcpy(d_in, h_in, size * sizeof(float), cudaMemcpyHostToDevice);

    dim3 block_dim(TILE, TILE);
    dim3 grid_dim((WIDTH + TILE - 1) / TILE, (HEIGHT + TILE - 1) / TILE);

    struct { const char* name; void (*kernel)(const float*, float*, int, int); } kernels[] = {
        {"transpose_coalesced", transpose_coalesced},
        {"transpose_strided",   transpose_strided},
        {"transpose_shared",    transpose_shared},
    };

    printf("\n=== Matrix Transpose: Coalesced vs Strided (%dx%d) ===\n", WIDTH, HEIGHT);
    printf("%-22s %-12s %-12s %s\n", "Kernel", "Time (ms)", "Speedup", "Correct?");
    printf("---------------------------------------------------------\n");

    double base = 0.0;
    for (auto& k : kernels) {
        cudaMemset(d_out, 0, size * sizeof(float));
        GpuTimer t;
        t.start();
        k.kernel<<<grid_dim, block_dim>>>(d_in, d_out, WIDTH, HEIGHT);
        t.stop();
        t.sync();
        float ms = t.elapsed_millis();

        float* h_out = new float[size];
        cudaMemcpy(h_out, d_out, size * sizeof(float), cudaMemcpyDeviceToHost);
        bool correct = verify(h_in, h_out, WIDTH, HEIGHT);
        delete[] h_out;

        if (base == 0.0) base = ms;
        printf("%-22s %-12.3f %-12.2f %s\n", k.name, ms, base / ms,
               correct ? "OK" : "FAIL");
    }

    cudaFree(d_in);
    cudaFree(d_out);
    delete[] h_in;
    return 0;
}
