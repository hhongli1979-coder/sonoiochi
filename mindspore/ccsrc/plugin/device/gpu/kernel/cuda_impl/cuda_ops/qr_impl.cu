#include <math.h>
#include "qr_impl.cuh"

template <typename T, typename S> // 函数模板定义
void CalQr(const size_t size, const T *input, const bool full_matrices, 
                            S *output, const uint32_t &device_id, cudaStream_t cuda_stream){
  T N = 0;
  cudaMemcpy(&N, &input[0], sizeof(T), cudaMemcpyDeviceToHost);
  if(N == 1){
    QrOne<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(size,output)
  } else {
    N = full_matrices ? static_cast<double>(N + 1) : static_cast<double>(N);
    double M = (N - 1) / 2;
    Qr<<<CUDA_BLOCKS(device_id, outer_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(input, bound, outer_size,
                                                                                          inner_size, output);
  }
  return;
}

template 
CUDA_LIB_EXPORT void CalQr<half>(const size_t size, const half *input, const bool full_matrices, 
                            half *output, const uint32_t &device_id, cudaStream_t cuda_stream);
template 
CUDA_LIB_EXPORT void CalQr<float>(const size_t size, const float *input, const bool full_matrices, 
                            float *output, const uint32_t &device_id, cudaStream_t cuda_stream);
template 
CUDA_LIB_EXPORT void CalQr<double>(const size_t size, const double *input, const bool full_matrices, 
                            double *output, const uint32_t &device_id, cudaStream_t cuda_stream);
template 
CUDA_LIB_EXPORT void CalQr<std::complex<float>>(const size_t size, const complex64 *input, const bool full_matrices, 
                            complex64 *output, const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalQr<std::complex<double>>(const size_t size, const complex128 *input, const bool full_matrices, 
                            complex128 *output, const uint32_t &device_id, cudaStream_t cuda_stream);

template <typename T, typename S>
__global__ void Qr(const T *input, const S bound, const size_t outer_size, const size_t inner_size, S *output) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < outer_size * inner_size;
       pos += gridDim.x * blockDim.x) {
  // 实现代码
  }
  return;
}    