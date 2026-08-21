// The repository already contains a fully annotated, CUTLASS-free WGMMA GEMM.
// Include it here so this Hopper chapter owns an independently buildable target
// while keeping one canonical implementation of the delicate PTX descriptors.
#include "../../06-tensorcore/hopper_wgmma_gemm.cu"
