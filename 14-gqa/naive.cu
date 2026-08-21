#include "helpers.h"

void gemm(const float* A, const float* B, float* C, int M, int N, int K) {}

__global__ void gqa(const float* q, const float* k, const float* v, float* o,
                    const int query_heads, const int kv_heads,
                    const int sequence, const int head_dim, const bool causal) {
}

int main(int argc, char** argv) { return 0; }