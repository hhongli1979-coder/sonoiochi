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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/masked_select_grad_impl.cuh"
#include <cub/cub.cuh>
#include <algorithm>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/util.cuh"

struct BoolToSize {
  typedef size_t index_type;

  __device__ index_type operator()(bool x) const { return x ? 1 : 0; }
};

template <typename T>
__global__ void MaskedSelectGradKernel(T *broadcasted_input_grad_ptr, const size_t *index_ptr, T *output_grad_ptr,
                                       size_t index_size) {
  // e.g., [0, 0, 1, 2, 2], the fill_index is 0 and 1, the output_ptr[0] = input_ptr[2], output_ptr[1] = input_ptr[3]
  for (size_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < index_size; tid += blockDim.x * gridDim.x) {
    bool is_write = (tid != 0 && index_ptr[tid] != index_ptr[tid - 1]) || (tid == 0 && index_ptr[tid]);
    if (is_write) {
      size_t fill_index = index_ptr[tid] - 1;
      broadcasted_input_grad_ptr[tid] = output_grad_ptr[fill_index];
    }
  }
}

template <typename T>
cudaError_t MaskedSelectGrad(size_t output_num,T *input_grad_ptr, bool *mask_ptr, size_t *index_ptr,
                              T *output_grad_ptr, T * input_broadcast_grad_ptr, cudaStream_t cuda_stream) {
  // using cub to calculate prefix sum of 01 transformed sequence
  BoolToSize op;
  cub::TransformInputIterator<size_t, BoolToSize, const bool *> iter(mask_ptr, op);
  size_t temp_storage_bytes = 0;
  (void)cub::DeviceScan::InclusiveSum(nullptr, temp_storage_bytes, iter, index_ptr, output_num, cuda_stream);
  void *d_temp_storage = nullptr;
  (void)cudaMalloc(&d_temp_storage, temp_storage_bytes);
  (void)cub::DeviceScan::InclusiveSum(d_temp_storage, temp_storage_bytes, iter, index_ptr, output_num, cuda_stream);

  // Extract the first index to appear and transform into output index
  if (input_broadcast_grad_ptr != nullptr) {
    MaskedSelectGradKernel<<<GET_BLOCKS(output_num), GET_THREADS, 0, cuda_stream>>>(input_broadcast_grad_ptr, index_ptr,
                                                                                    output_grad_ptr, output_num);
  } else {
    MaskedSelectGradKernel<<<GET_BLOCKS(output_num), GET_THREADS, 0, cuda_stream>>>(input_grad_ptr, index_ptr,
                                                                                    output_grad_ptr, output_num);
  }
  (void)cudaFree(d_temp_storage);
  return GetCudaStatus();
}

template CUDA_LIB_EXPORT cudaError_t MaskedSelectGrad<uint8_t>(size_t output_num,
  uint8_t *input_grad_ptr, bool *mask_ptr, size_t *index_ptr, 
   uint8_t *output_grad_ptr,  uint8_t * input_broadcast_grad_ptr, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t MaskedSelectGrad<uint16_t>(size_t output_num,
  uint16_t *input_grad_ptr, bool *mask_ptr, size_t *index_ptr, 
   uint16_t *output_grad_ptr,  uint16_t * input_broadcast_grad_ptr, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t MaskedSelectGrad<uint32_t>(size_t output_num,
  uint32_t *input_grad_ptr, bool *mask_ptr, size_t *index_ptr, 
   uint32_t *output_grad_ptr, uint32_t * input_broadcast_grad_ptr, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t MaskedSelectGrad<uint64_t>(size_t output_num,
  uint64_t *input_grad_ptr, bool *mask_ptr, size_t *index_ptr, 
   uint64_t *output_grad_ptr, uint64_t * input_broadcast_grad_ptr, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t MaskedSelectGrad<int8_t>(size_t output_num,
  int8_t *input_grad_ptr, bool *mask_ptr, size_t *index_ptr, 
   int8_t *output_grad_ptr, int8_t * input_broadcast_grad_ptr, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t MaskedSelectGrad<int16_t>(size_t output_num,
  int16_t *input_grad_ptr, bool *mask_ptr, size_t *index_ptr, 
   int16_t *output_grad_ptr, int16_t * input_broadcast_grad_ptr, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t MaskedSelectGrad<int32_t>(size_t output_num,
  int32_t *input_grad_ptr, bool *mask_ptr, size_t *index_ptr, 
   int32_t *output_grad_ptr, int32_t * input_broadcast_grad_ptr, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t MaskedSelectGrad<int64_t>(size_t output_num,
  int64_t *input_grad_ptr, bool *mask_ptr, size_t *index_ptr, 
   int64_t *output_grad_ptr, int64_t * input_broadcast_grad_ptr, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t MaskedSelectGrad<half>(size_t output_num,
  half *input_grad_ptr, bool *mask_ptr, size_t *index_ptr, 
   half *output_grad_ptr, half * input_broadcast_grad_ptr, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t MaskedSelectGrad<float>(size_t output_num,
  float *input_grad_ptr, bool *mask_ptr, size_t *index_ptr, 
   float *output_grad_ptr, float * input_broadcast_grad_ptr, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT cudaError_t MaskedSelectGrad<double>(size_t output_num,
  double *input_grad_ptr, bool *mask_ptr, size_t *index_ptr, 
   double *output_grad_ptr, double * input_broadcast_grad_ptr, cudaStream_t cuda_stream);
