/**
 * Copyright 2022 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/masked_select_impl.cuh"
#include <cub/cub.cuh>
#include <algorithm>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/complex.h"

template <typename T>
using Complex = mindspore::utils::Complex<T>;

struct BoolToSize {
  typedef size_t index_type;

  __device__ index_type operator()(bool x) const { return x ? 1 : 0; }
};

__device__ __forceinline__ size_t Index(const size_t &index, const size_t &dim) { return dim == 1 ? 0 : index; }

template <typename T>
__global__ void MaskedSelectKernel(const T *input_ptr, const size_t *index_ptr, T *output_ptr, size_t index_size) {
  // e.g., [0, 0, 1, 2, 2], the fill_index is 0 and 1, the output_ptr[0] = input_ptr[2], output_ptr[1] = input_ptr[3]
  for (size_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < index_size; tid += blockDim.x * gridDim.x) {
    bool is_write = (tid != 0 && index_ptr[tid] != index_ptr[tid - 1]) || (tid == 0 && index_ptr[tid]);
    if (is_write) {
      size_t fill_index = index_ptr[tid] - 1;
      output_ptr[fill_index] = input_ptr[tid];
    }
  }
}

template <typename T>
cudaError_t MaskedSelect(size_t output_num, T *input_ptr, bool *mask_ptr, size_t *index_ptr, T *output_ptr,
                         cudaStream_t cuda_stream) {
  // using cub to calculate prefix sum of 01 transformed sequence
  BoolToSize op;
  cub::TransformInputIterator<size_t, BoolToSize, const bool *> iter(mask_ptr, op);
  size_t temp_storage_bytes = 0;
  (void)cub::DeviceScan::InclusiveSum(nullptr, temp_storage_bytes, iter, index_ptr, output_num, cuda_stream);
  void *d_temp_storage = nullptr;
  (void)cudaMalloc(&d_temp_storage, temp_storage_bytes);
  (void)cub::DeviceScan::InclusiveSum(d_temp_storage, temp_storage_bytes, iter, index_ptr, output_num, cuda_stream);

  // Extract the first index to appear and transform into output index
  MaskedSelectKernel<<<GET_BLOCKS(output_num), GET_THREADS, 0, cuda_stream>>>(input_ptr, index_ptr, output_ptr,
                                                                              output_num);
  (void)cudaFree(d_temp_storage);
  return GetCudaStatus();
}

template CUDA_LIB_EXPORT cudaError_t MaskedSelect<uint8_t>(size_t output_num, uint8_t *input_ptr, bool *mask_ptr,
                                                           size_t *index_ptr, uint8_t *output_ptr,
                                                           cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t MaskedSelect<uint16_t>(size_t output_num, uint16_t *input_ptr, bool *mask_ptr,
                                                            size_t *index_ptr, uint16_t *output_ptr,
                                                            cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t MaskedSelect<uint32_t>(size_t output_num, uint32_t *input_ptr, bool *mask_ptr,
                                                            size_t *index_ptr, uint32_t *output_ptr,
                                                            cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t MaskedSelect<uint64_t>(size_t output_num, uint64_t *input_ptr, bool *mask_ptr,
                                                            size_t *index_ptr, uint64_t *output_ptr,
                                                            cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t MaskedSelect<int8_t>(size_t output_num, int8_t *input_ptr, bool *mask_ptr,
                                                          size_t *index_ptr, int8_t *output_ptr,
                                                          cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t MaskedSelect<int16_t>(size_t output_num, int16_t *input_ptr, bool *mask_ptr,
                                                           size_t *index_ptr, int16_t *output_ptr,
                                                           cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t MaskedSelect<int32_t>(size_t output_num, int32_t *input_ptr, bool *mask_ptr,
                                                           size_t *index_ptr, int32_t *output_ptr,
                                                           cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t MaskedSelect<int64_t>(size_t output_num, int64_t *input_ptr, bool *mask_ptr,
                                                           size_t *index_ptr, int64_t *output_ptr,
                                                           cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t MaskedSelect<half>(size_t output_num, half *input_ptr, bool *mask_ptr,
                                                        size_t *index_ptr, half *output_ptr, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t MaskedSelect<float>(size_t output_num, float *input_ptr, bool *mask_ptr,
                                                         size_t *index_ptr, float *output_ptr,
                                                         cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t MaskedSelect<double>(size_t output_num, double *input_ptr, bool *mask_ptr,
                                                          size_t *index_ptr, double *output_ptr,
                                                          cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t MaskedSelect<bool>(size_t output_num, bool *input_ptr, bool *mask_ptr,
                                                        size_t *index_ptr, bool *output_ptr, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t MaskedSelect<Complex<float>>(size_t output_num, Complex<float> *input_ptr,
                                                                  bool *mask_ptr, size_t *index_ptr,
                                                                  Complex<float> *output_ptr, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t MaskedSelect<Complex<double>>(size_t output_num, Complex<double> *input_ptr,
                                                                   bool *mask_ptr, size_t *index_ptr,
                                                                   Complex<double> *output_ptr,
                                                                   cudaStream_t cuda_stream);
