#include <cuda_runtime.h>

#include <cute/tensor.hpp>

#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    cudaError_t error = (call);                                              \
    if (error != cudaSuccess) {                                              \
      std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(error));  \
      std::exit(EXIT_FAILURE);                                               \
    }                                                                        \
  } while (0)

// Copy six logically adjacent values from a view whose physical columns have
// gaps. The fragment is private, owning storage intended to live in registers.
__global__ void fragment_example(float const* input, float* output)
{
  using namespace cute;

  // address(row, column) = row + 8 * column, so the six logical values
  // occupy input offsets 0, 1, 8, 9, 16, and 17.
  auto strided_layout = make_layout(make_shape(_2{}, _3{}),
                                    make_stride(_1{}, _8{}));
  Tensor source = make_tensor(make_gmem_ptr(input), strided_layout);

  // This keeps the (2, 3) shape and float value type, but creates owning,
  // compact storage with fragment-friendly mode-0 ordering.
  Tensor fragment = make_fragment_like(source);

  // Gather through source's strided layout into six per-thread values. In
  // optimized code these normally reside in registers (unless they spill).
  copy(source, fragment);

  // To change the element type, use make_fragment_like<NewType>(source).
  Tensor destination = make_tensor(make_gmem_ptr(output),
                                   make_layout(make_shape(_2{}, _3{})));
  copy(fragment, destination);
}

int main()
{
  using namespace cute;

  auto source_layout = make_layout(make_shape(_2{}, _3{}),
                                   make_stride(_1{}, _8{}));
  auto fragment_layout = make_fragment_like(source_layout);

  std::printf("source layout:   ");
  print(source_layout);
  std::printf("\nfragment layout: ");
  print(fragment_layout);
  std::printf("\n\n");

  float host_input[18] = {};
  host_input[0] = 10.0f;
  host_input[1] = 11.0f;
  host_input[8] = 20.0f;
  host_input[9] = 21.0f;
  host_input[16] = 30.0f;
  host_input[17] = 31.0f;

  float* device_input = nullptr;
  float* device_output = nullptr;
  float host_output[6] = {};

  CUDA_CHECK(cudaMalloc(&device_input, sizeof(host_input)));
  CUDA_CHECK(cudaMalloc(&device_output, sizeof(host_output)));
  CUDA_CHECK(cudaMemcpy(device_input, host_input, sizeof(host_input),
                        cudaMemcpyHostToDevice));

  fragment_example<<<1, 1>>>(device_input, device_output);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(host_output, device_output, sizeof(host_output),
                        cudaMemcpyDeviceToHost));

  // Mode 0 varies fastest, so each adjacent pair is one logical column.
  std::printf("compact output:  ");
  for (float value : host_output) {
    std::printf("%.0f ", value);
  }
  std::printf("\nexpected:        10 11 20 21 30 31\n");

  bool passed = true;
  float const expected[6] = {10, 11, 20, 21, 30, 31};
  for (int i = 0; i < 6; ++i) {
    passed &= host_output[i] == expected[i];
  }

  CUDA_CHECK(cudaFree(device_input));
  CUDA_CHECK(cudaFree(device_output));

  std::printf("%s\n", passed ? "PASS" : "FAIL");
  return passed ? 0 : 1;
}
