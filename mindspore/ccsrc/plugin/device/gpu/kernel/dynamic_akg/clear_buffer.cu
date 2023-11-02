#include "addv2_impl.cuh"

template <typename T>
__global__ void ClearBufferKernel(const T *data, const T value, const int nums) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < nums; pos += blockDim.x * gridDim.x) {
    data[pos] = value;
  }
}

template <typename T>
cudaError_t CudaClearBuffer(const T *data, const T value, const int nums, cudaStream_t stream) {
  ClearBufferKernel<T><<<(nums + 255) / 256, 256, 0, stream>>>(data, value, nums);
  return GetCudaStatus();
}