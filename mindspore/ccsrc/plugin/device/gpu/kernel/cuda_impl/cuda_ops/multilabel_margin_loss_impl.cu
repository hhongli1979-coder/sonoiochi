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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/multilabel_margin_loss_impl.cuh"
#include "include/cuda_fp16.h"
#include "mindapi/base/types.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/util.cuh"

template <typename T>
__global__ void MultilabelMarginLossZeroKernel(const T *input, const int64_t *target, bool *is_target, int *breakidx,
                                               const int batch_size, int class_num, int64_t reduction, T *output) {
  bool Zero = false;
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < batch_size * class_num; pos += gridDim.x * blockDim.x) {
    is_target[pos] = Zero;
  }
  return;
}

template <typename T>
__global__ void MultilabelMarginLossPreHandleKernel(const T *input, const int64_t *target, bool *is_target,
                                                    int *breakidx, const int batch_size, int class_num,
                                                    int64_t reduction, T *output) {
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < batch_size; pos += gridDim.x * blockDim.x) {
    // get bid
    int bid = pos;

    // get address of input
    bool *is_target_b = is_target + bid * class_num;
    const int64_t *target_b = target + bid * class_num;

    // zero output
    output[bid] = 0;

    // get is_target
    for (int dt = 0; dt < class_num; dt++) {
      int64_t cidx = target_b[dt];
      if (cidx < 0) {
        breakidx[bid] = dt;
        break;
      } else {
        is_target_b[cidx] = true;
      }
    }
  }
  return;
}

template <typename T>
__global__ void MultilabelMarginLossKernel(const T *input, const int64_t *target, bool *is_target, int *breakidx,
                                           const int batch_size, int class_num, int64_t reduction, T *output) {
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < batch_size * class_num; pos += gridDim.x * blockDim.x) {
    // get bid and tid
    int bid = pos / class_num % batch_size;
    int tid = pos % class_num;

    // get address of input
    bool *is_target_b = is_target + bid * class_num;
    const T *input_b = input + bid * class_num;
    const int64_t *target_b = target + bid * class_num;
    T *output_b = output + bid;

    // calculate loss
    int64_t cidx = target_b[tid];
    if (tid < breakidx[bid]) {
      T input_tgt = input_b[cidx];
      for (int dt = 0; dt < class_num; dt++) {
        if (is_target_b[dt] == false) {
          T z = 1 - input_tgt + input_b[dt];
          if (z > 0) {
            MsAtomicAdd(output_b, z / class_num);
          }
        }
      }
    }
  }
  return;
}

template <typename T>
__global__ void MultilabelMarginLossReductionMeanKernel(const T *input, const int64_t *target, bool *is_target,
                                                        int *breakidx, const int batch_size, int class_num,
                                                        int64_t reduction, T *output) {
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < 1; pos += gridDim.x * blockDim.x) {
    T totalSum = 0;
    for (int dt = 0; dt < batch_size; dt++) {
      totalSum += output[dt];
    }
    *output = totalSum / batch_size;
  }
  return;
}

template <typename T>
__global__ void MultilabelMarginLossReductionSumKernel(const T *input, const int64_t *target, bool *is_target,
                                                       int *breakidx, const int batch_size, int class_num,
                                                       int64_t reduction, T *output) {
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < 1; pos += gridDim.x * blockDim.x) {
    T totalSum = 0;
    for (int dt = 0; dt < batch_size; dt++) {
      totalSum += output[dt];
    }
    *output = totalSum;
  }
  return;
}

template <>
__global__ void MultilabelMarginLossZeroKernel(const half *input, const int64_t *target, bool *is_target, int *breakidx,
                                               const int batch_size, int class_num, int64_t reduction, half *output) {
  bool Zero = false;
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < batch_size * class_num; pos += gridDim.x * blockDim.x) {
    is_target[pos] = Zero;
  }
  return;
}

template <>
__global__ void MultilabelMarginLossPreHandleKernel(const half *input, const int64_t *target, bool *is_target,
                                                    int *breakidx, const int batch_size, int class_num,
                                                    int64_t reduction, half *output) {
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < batch_size; pos += gridDim.x * blockDim.x) {
    // get bid
    int bid = pos;

    // get address of input
    bool *is_target_b = is_target + bid * class_num;
    const int64_t *target_b = target + bid * class_num;

    // zero output
    output[bid] = 0;

    // get is_target
    for (int dt = 0; dt < class_num; dt++) {
      int64_t cidx = target_b[dt];
      if (cidx < 0) {
        breakidx[bid] = dt;
        break;
      } else {
        is_target_b[cidx] = true;
      }
    }
  }
  return;
}

template <>
__global__ void MultilabelMarginLossKernel(const half *input, const int64_t *target, bool *is_target, int *breakidx,
                                           const int batch_size, int class_num, int64_t reduction, half *output) {
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < batch_size * class_num; pos += gridDim.x * blockDim.x) {
    int bid = pos / class_num % batch_size;
    int tid = pos % class_num;

    bool *is_target_b = is_target + bid * class_num;
    const half *input_b = input + bid * class_num;
    const int64_t *target_b = target + bid * class_num;
    half *output_b = output + bid;

    int64_t cidx = target_b[tid];
    if (tid < breakidx[bid]) {
      float input_tgt = __half2float(input_b[cidx]);
      for (int dt = 0; dt < class_num; dt++) {
        if (is_target_b[dt] == false) {
          half z = __float2half(1 - input_tgt + __half2float(input_b[dt]));
          if (z > __float2half(0.0)) {
            MsAtomicAdd(output_b, __float2half(__half2float(z) / class_num));
          }
        }
      }
    }
  }
  return;
}

template <>
__global__ void MultilabelMarginLossReductionMeanKernel(const half *input, const int64_t *target, bool *is_target,
                                                        int *breakidx, const int batch_size, int class_num,
                                                        int64_t reduction, half *output) {
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < 1; pos += gridDim.x * blockDim.x) {
    half totalSum = 0;
    for (int dt = 0; dt < batch_size; dt++) {
      totalSum += output[dt];
    }
    *output = __float2half(__half2float(totalSum) / batch_size);
  }
  return;
}

template <>
__global__ void MultilabelMarginLossReductionSumKernel(const half *input, const int64_t *target, bool *is_target,
                                                       int *breakidx, const int batch_size, int class_num,
                                                       int64_t reduction, half *output) {
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < 1; pos += gridDim.x * blockDim.x) {
    half totalSum = 0;
    for (int dt = 0; dt < batch_size; dt++) {
      totalSum += output[dt];
    }
    *output = totalSum;
  }
  return;
}

template <typename T>
void CalMultilabelMarginLoss(const T *input, const int64_t *target, bool *is_target, int *breakidx,
                             const int batch_size, int class_num, int64_t reduction, T *output,
                             const uint32_t &device_id, cudaStream_t cuda_stream) {
  MultilabelMarginLossZeroKernel<<<CUDA_BLOCKS(device_id, batch_size * class_num), CUDA_THREADS(device_id), 0,
                                   cuda_stream>>>(input, target, is_target, breakidx, batch_size, class_num, reduction,
                                                  output);
  MultilabelMarginLossPreHandleKernel<<<CUDA_BLOCKS(device_id, batch_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(
    input, target, is_target, breakidx, batch_size, class_num, reduction, output);
  MultilabelMarginLossKernel<<<CUDA_BLOCKS(device_id, batch_size * class_num), CUDA_THREADS(device_id), 0,
                               cuda_stream>>>(input, target, is_target, breakidx, batch_size, class_num, reduction,
                                              output);
  if (reduction == 1) {
    MultilabelMarginLossReductionMeanKernel<<<CUDA_BLOCKS(device_id, 1), CUDA_THREADS(device_id), 0, cuda_stream>>>(
      input, target, is_target, breakidx, batch_size, class_num, reduction, output);
  } else if (reduction == 2) {
    MultilabelMarginLossReductionSumKernel<<<CUDA_BLOCKS(device_id, 1), CUDA_THREADS(device_id), 0, cuda_stream>>>(
      input, target, is_target, breakidx, batch_size, class_num, reduction, output);
  }

  return;
}

template CUDA_LIB_EXPORT void CalMultilabelMarginLoss<half>(const half *input, const int64_t *target, bool *is_target,
                                                            int *breakidx, const int batch_size, int class_num,
                                                            int64_t reduction, half *output, const uint32_t &device_id,
                                                            cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalMultilabelMarginLoss<float>(const float *input, const int64_t *target, bool *is_target,
                                                             int *breakidx, const int batch_size, int class_num,
                                                             int64_t reduction, float *output,
                                                             const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalMultilabelMarginLoss<double>(const double *input, const int64_t *target,
                                                              bool *is_target, int *breakidx, const int batch_size,
                                                              int class_num, int64_t reduction, double *output,
                                                              const uint32_t &device_id, cudaStream_t cuda_stream);
