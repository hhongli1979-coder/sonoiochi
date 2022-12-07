/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "cumulativelogsumexp_impl.cuh"

template <typename T>
__global__ void Copy(T *input, T *output, size_t size) {
  size_t step = blockDim.x * gridDim.x;
  for (size_t write_index = blockIdx.x * blockDim.x + threadIdx.x; write_index < size; write_index += step) {
    input[write_index] = output[write_index];
  }
}
template <typename T>
__global__ void CopyExp(double *input, T *output, size_t size) {
  size_t step = blockDim.x * gridDim.x;
  for (size_t write_index = blockIdx.x * blockDim.x + threadIdx.x; write_index < size; write_index += step) {
    input[write_index] = exp(static_cast<double>(output[write_index]));
  }
}

template <typename T>
__global__ void LeftMoveSum(const T *input, T *output, size_t dim0, size_t dim1, size_t dim2, size_t stride,
                            size_t stride2) {
  size_t num = dim0 * dim2;
  size_t i, k, offset;
  size_t step = blockDim.x * gridDim.x;
  for (size_t write_index = blockIdx.x * blockDim.x + threadIdx.x; write_index < num; write_index += step) {
    i = write_index / dim2 % dim0;
    k = write_index % dim2;
    offset = i * stride + k;
    for (size_t j = 0; j < dim1; ++j) {
      size_t read_index = j * stride2 + offset;
      if (j == 0) {
        auto type_size = sizeof(T);
        const half MIN_HALF = -6.550e+04;
        const float MIN_FLOAT = -3.4028235e+38;
        const double MIN_DOUBLE = -1.79769313e+308;
        if (type_size == 2) {
          output[read_index] = MIN_HALF;
        } else if (type_size == 4) {
          output[read_index] = MIN_FLOAT;
        } else if (type_size == 8) {
          output[read_index] = MIN_DOUBLE;
        }
      } else {
        size_t read_index2 = (j - 1) * stride2 + offset;
        output[read_index] = input[read_index2];
      }
    }
  }
}

template <typename T>
__global__ void RightMoveSum(const T *input, T *output, size_t dim0, size_t dim1, size_t dim2, size_t stride,
                             size_t stride2) {
  size_t num = dim0 * dim2;
  size_t i, k, offset;
  size_t step = blockDim.x * gridDim.x;
  for (size_t write_index = blockIdx.x * blockDim.x + threadIdx.x; write_index < num; write_index += step) {
    i = write_index / dim2 % dim0;
    k = write_index % dim2;
    offset = i * stride + k;
    for (int j = dim1 - 1; j >= 0; --j) {
      size_t read_index = j * stride2 + offset;
      if (j == dim1 - 1) {
        auto type_size = sizeof(T);
        const half MIN_HALF = -6.550e+04;
        const float MIN_FLOAT = -3.4028235e+38;
        const double MIN_DOUBLE = -1.79769313e+308;
        if (type_size == 2) {
          output[read_index] = MIN_HALF;
        } else if (type_size == 4) {
          output[read_index] = MIN_FLOAT;
        } else if (type_size == 8) {
          output[read_index] = MIN_DOUBLE;
        }
      } else {
        size_t read_index2 = (j + 1) * stride2 + offset;
        output[read_index] = input[read_index2];
      }
    }
  }
}

template <typename T>
__global__ void CumulativeLogsumexpKernelReverse(const T *input, T *output, double *caltmp, size_t dim0,
                                                 size_t dim1, size_t dim2, size_t stride, size_t stride2) {
  size_t num = dim0 * dim2;
  size_t i, k, offset;
  size_t step = blockDim.x * gridDim.x;
  for (size_t write_index = blockIdx.x * blockDim.x + threadIdx.x; write_index < num; write_index += step) {
    i = write_index / dim2 % dim0;
    k = write_index % dim2;
    offset = i * stride + k;
    for (int j = dim1 - 1; j >= 0; --j) {
      size_t read_index = j * stride2 + offset;
      if (j == dim1 - 1) {
        output[read_index] = input[read_index];
        caltmp[read_index] = exp(static_cast <double>(input[read_index]));
      } else {
        size_t read_index2 = (j + 1) * stride2 + offset;
        // caltmp[read_index] = log(exp(static_cast<double>(caltmp[read_index2]))
        //                            + exp(static_cast<double>(input[read_index])));
        caltmp[read_index] = caltmp[read_index2] + exp(static_cast <double>(input[read_index]));
        output[read_index] = static_cast <T> (log(caltmp[read_index]));
      }
    }
  }
}

template <typename T>
__global__ void CumulativeLogsumexpKernel(const T *input, T *output, double *caltmp, size_t dim0,
                                          size_t dim1, size_t dim2, size_t stride, size_t stride2) {
  size_t num = dim0 * dim2;
  size_t i, k, offset;
  size_t step = blockDim.x * gridDim.x;
  for (size_t write_index = blockIdx.x * blockDim.x + threadIdx.x; write_index < num; write_index += step) {
    i = write_index / dim2 % dim0;
    k = write_index % dim2;
    offset = i * stride + k;
    for (size_t j = 0; j < dim1; ++j) {
      size_t read_index = j * stride2 + offset;
      if (j == 0) {
        output[read_index] = input[read_index];
        // caltmp[read_index] = output[read_index];
        caltmp[read_index] = exp(static_cast <double>(input[read_index]));
      } else {
        size_t read_index2 = (j - 1) * stride2 + offset;
        // caltmp[read_index] = log(exp(static_cast<double>(caltmp[read_index2]))
        //                            + exp(static_cast<double>(input[read_index])));
        caltmp[read_index] = caltmp[read_index2] + exp(static_cast <double>(input[read_index]));
        output[read_index] = static_cast <T> (log(caltmp[read_index]));
      }
    }
  }
}
template <typename T>
void CumulativeLogsumexp(const T *input, T *output, T *workspace, double *caltmp, size_t dim0,
                         size_t dim1, size_t dim2, size_t stride, size_t stride2,
                         bool exclusive_, bool reverse_, const uint32_t &device_id, cudaStream_t stream) {
  int size = dim0 * dim2;
  if (exclusive_) {
    if (reverse_) {
      CopyExp<<<CUDA_BLOCKS(device_id, size * dim1), CUDA_THREADS(device_id), 0, stream>>>(caltmp, output, size * dim1);
      CumulativeLogsumexpKernelReverse<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, stream>>>(
        input, output, caltmp, dim0, dim1, dim2, stride, stride2);
      Copy<<<CUDA_BLOCKS(device_id, size * dim1), CUDA_THREADS(device_id), 0, stream>>>(workspace, output, size * dim1);
      RightMoveSum<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, stream>>>(workspace, output,
                                                                                dim0, dim1, dim2, stride, stride2);
    } else {
      CopyExp<<<CUDA_BLOCKS(device_id, size * dim1), CUDA_THREADS(device_id), 0, stream>>>(caltmp, output, size * dim1);
      CumulativeLogsumexpKernel<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, stream>>>(
        input, output, caltmp, dim0, dim1, dim2, stride, stride2);
      Copy<<<CUDA_BLOCKS(device_id, size * dim1), CUDA_THREADS(device_id), 0, stream>>>(workspace, output, size * dim1);
      LeftMoveSum<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, stream>>>(workspace, output,
                                                                                dim0, dim1, dim2, stride, stride2);
    }
  } else {
    if (reverse_) {
      CopyExp<<<CUDA_BLOCKS(device_id, size * dim1), CUDA_THREADS(device_id), 0, stream>>>(caltmp, output, size * dim1);
      CumulativeLogsumexpKernelReverse<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, stream>>>(
        input, output, caltmp, dim0, dim1, dim2, stride, stride2);
    } else {
      CopyExp<<<CUDA_BLOCKS(device_id, size * dim1), CUDA_THREADS(device_id), 0, stream>>>(caltmp, output, size * dim1);
      CumulativeLogsumexpKernel<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, stream>>>(
        input, output, caltmp, dim0, dim1, dim2, stride, stride2);
    }
  }
  return;
}

template CUDA_LIB_EXPORT void CumulativeLogsumexp<double>(const double *input, double *output, double *workspace,
                                double *caltmp, size_t dim0, size_t dim1, size_t dim2, size_t stride, size_t stride2,
                                bool exclusive_, bool reverse_, const uint32_t &device_id, cudaStream_t stream);
template CUDA_LIB_EXPORT void CumulativeLogsumexp<float>(const float *input, float *output, float *workspace,
                                double *caltmp,  size_t dim0, size_t dim1, size_t dim2, size_t stride, size_t stride2,
                                bool exclusive_, bool reverse_, const uint32_t &device_id, cudaStream_t stream);
template CUDA_LIB_EXPORT void CumulativeLogsumexp<half>(const half *input, half *output, half *workspace,
                                double *caltmp,  size_t dim0, size_t dim1, size_t dim2, size_t stride, size_t stride2,
                                bool exclusive_, bool reverse_, const uint32_t &device_id, cudaStream_t stream);
