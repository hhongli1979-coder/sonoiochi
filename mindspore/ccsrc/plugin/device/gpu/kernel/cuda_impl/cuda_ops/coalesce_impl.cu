/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include <algorithm>
#include "coalesce_impl.cuh"
#include "include/cuda_fp16.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/util.cuh"

template <typename T, typename V>
__global__ void FlattenIndicesKernel(const T *input, T *output, V *shape, int indices_num) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < indices_num) {
    output[i] = input[i] * shape[1] + input[i + indices_num];
  }
}

template <typename T, typename V>
void FlattenIndices(const T *input, T *output, V *shape, int indices_num, cudaStream_t cuda_stream) {
  FlattenIndicesKernel<<<GET_BLOCKS(indices_num), GET_THREADS, 0, cuda_stream>>>(input, output, shape, indices_num);
  return;
}

template <typename T, typename V>
__global__ void ConvertTo2DIndicesKernel(T *input, T *output, V *shape, int indices_num) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < indices_num) {
    output[i] = input[i] / shape[1];
    output[i + indices_num] = input[i] % shape[1];
  }
}

template <typename T, typename V>
void ConvertTo2DIndices(T *input, T *output, V *shape, int indices_num, cudaStream_t cuda_stream) {
  ConvertTo2DIndicesKernel<<<GET_BLOCKS(indices_num), GET_THREADS, 0, cuda_stream>>>(input, output, shape, indices_num);
  return;
}

template <typename T>
__global__ void ClearOutputMem(T *output, int num) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < num) {
    output[i] = static_cast<T>(0);
  }
}

template <typename T, typename S>
__global__ void CalUniqueValuesdKernel(const T *indices, S *update, S *output, int values_num) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < values_num) {
    T index = indices[i];
    if (index < values_num) {
      MsAtomicAdd(&output[index], update[i]);
    }
  }
}

template <typename T, typename S>
void CalUniqueValues(const T *indices, S *update, S *output, int unique_num, int values_num, cudaStream_t stream) {
  ClearOutputMem<<<GET_BLOCKS(values_num), GET_THREADS, 0, stream>>>(output, unique_num);
  CalUniqueValuesdKernel<<<GET_BLOCKS(values_num), GET_THREADS, 0, stream>>>(indices, update, output, values_num);
  return;
}

template <typename T>
__global__ void CopyShapeKernel(T *input, T *output, int dims) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < dims) {
    output[i] = input[i];
  }
}

template <typename T>
void CopyShape(T *input, T *output, int dims, cudaStream_t stream) {
  CopyShapeKernel<<<1, dims, 0, stream>>>(input, output, dims);
}

template CUDA_LIB_EXPORT void FlattenIndices<int, long>(const int *input, int *output, long *shape, int indices_num,
                                                  cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void FlattenIndices<long, long>(const long *input, long *output, long *shape, int indices_num,
                                                   cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void FlattenIndices<int, int>(const int *input, int *output, int *shape, int indices_num,
                                                  cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void FlattenIndices<long, int>(const long *input, long *output, int *shape, int indices_num,
                                                   cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void ConvertTo2DIndices<int, int>(int *input, int *output, int *shape, int indices_num,
                                                           cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void ConvertTo2DIndices<long, long>(long *input, long *output, long *shape, int indices_num,
                                                             cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void ConvertTo2DIndices<int, long>(int *input, int *output, long *shape, int indices_num,
                                                            cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void ConvertTo2DIndices<long, int>(long *input, long *output, int *shape, int indices_num,
                                                            cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalUniqueValues<int, float>(const int *indices, float *update, float *output,
                                                          int unique_num, int values_num, cudaStream_t stream);
template CUDA_LIB_EXPORT void CalUniqueValues<long, float>(const long *indices, float *update, float *output,
                                                           int unique_num, int values_num, cudaStream_t stream);
template CUDA_LIB_EXPORT void CopyShape<int>(int *input, int *output, int dims, cudaStream_t stream);
template CUDA_LIB_EXPORT void CopyShape<long>(long *input, long *output, int dims, cudaStream_t stream);