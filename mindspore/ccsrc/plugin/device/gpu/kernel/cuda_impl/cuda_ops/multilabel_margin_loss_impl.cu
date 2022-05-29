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
#include "stdio.h"

const int64_t MAX_BATCH = 1024;

__device__ int64_t breakidx[MAX_BATCH];
__device__ int g_mutex;

template <typename T>

__global__ void MultilabelMarginLossKernel(const T *input, const int64_t *target, bool *is_target,
                                           const int64_t batch_size, int64_t class_num, int64_t reduction, T *output) {
  for (int64_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < batch_size * class_num;
       pos += gridDim.x * blockDim.x) {
    if (pos == 0) {
      for (int64_t dt = 0; dt < batch_size; dt++) {
        *(output + dt) = 0;
      }
      g_mutex = 0;
    }
    while (g_mutex != 0) {
    }

    int64_t bid = pos / class_num % batch_size;
    int64_t tid = pos % class_num;

    bool *is_target_b = is_target + bid * class_num;
    const T *input_b = input + bid * class_num;
    const int64_t *target_b = target + bid * class_num;
    T *output_b = output + bid;

    if (tid == 0) {
      for (int64_t dt = 0; dt < class_num; dt++) {
        int64_t cidx = target_b[dt];
        if (cidx < 0) {
          breakidx[bid] = dt;
          break;
        } else {
          is_target_b[cidx] = true;
        }
      }
    }

    MsAtomicAdd(reinterpret_cast<int *>(&g_mutex), 1);
    while (g_mutex != batch_size * class_num) {
    }

    int64_t cidx = target_b[tid];
    if (tid < breakidx[bid]) {
      T input_tgt = input_b[cidx];
      for (int64_t dt = 0; dt < class_num; dt++) {
        if (is_target_b[dt] == false) {
          T z = 1 - input_tgt + input_b[dt];
          if (z > 0) {
            z /= class_num;
            MsAtomicAdd(output_b, z);
          }
        }
      }
    }

    if (reduction != 0 && bid == 0 && tid == 0) {
      T totalSum = 0;
      for (int dt = 0; dt < batch_size; dt++) {
        totalSum += output[dt];
      }
      if (reduction == 1) {
        totalSum /= batch_size;
      }
      *output = totalSum;
    }
  }
  return;
}

template <>
__global__ void MultilabelMarginLossKernel(const half *input, const int64_t *target, bool *is_target,
                                           const int64_t batch_size, int64_t class_num, int64_t reduction,
                                           half *output) {
  for (int64_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < batch_size * class_num;
       pos += gridDim.x * blockDim.x) {
    if (pos == 0) {
      for (int64_t dt = 0; dt < batch_size; dt++) {
        *(output + dt) = 0;
      }
      g_mutex = 0;
    }
    while (g_mutex != 0) {
    }

    int64_t bid = pos / class_num % batch_size;
    int64_t tid = pos % class_num;

    bool *is_target_b = is_target + bid * class_num;
    const half *input_b = input + bid * class_num;
    const int64_t *target_b = target + bid * class_num;
    half *output_b = output + bid;

    if (tid == 0) {
      for (int64_t dt = 0; dt < class_num; dt++) {
        int64_t cidx = target_b[dt];
        if (cidx < 0) {
          breakidx[bid] = dt;
          break;
        } else {
          is_target_b[cidx] = true;
        }
      }
    }

    MsAtomicAdd(reinterpret_cast<int *>(&g_mutex), 1);
    while (g_mutex != batch_size * class_num) {
    }

    int64_t cidx = target_b[tid];
    if (tid < breakidx[bid]) {
      float input_tgt = __half2float(input_b[cidx]);
      for (int64_t dt = 0; dt < class_num; dt++) {
        if (is_target_b[dt] == false) {
          half z = __float2half(1 - input_tgt + __half2float(input_b[dt]));
          if (z > __float2half(0.0)) {
            z = __float2half(__half2float(z) / class_num);
            MsAtomicAdd(output_b, z);
          }
        }
      }
    }

    if (reduction != 0 && bid == 0 && tid == 0) {
      half totalSum = 0;
      for (int dt = 0; dt < batch_size; dt++) {
        totalSum += output[dt];
      }
      if (reduction == 1) {
        totalSum = __float2half(__half2float(totalSum) / batch_size);
      }
      *output = totalSum;
    }
  }
  return;
}

template <typename T>
void CalMultilabelMarginLoss(const T *input, const int64_t *target, bool *is_target, const int64_t batch_size,
                             int64_t class_num, int64_t reduction, T *output, const uint32_t &device_id,
                             cudaStream_t cuda_stream) {
  MultilabelMarginLossKernel<<<CUDA_BLOCKS(device_id, batch_size * class_num), CUDA_THREADS(device_id), 0,
                               cuda_stream>>>(input, target, is_target, batch_size, class_num, reduction, output);

  return;
}

template CUDA_LIB_EXPORT void CalMultilabelMarginLoss<half>(const half *input, const int64_t *target, bool *is_target,
                                                            const int64_t batch_size, int64_t class_num,
                                                            int64_t reduction, half *output, const uint32_t &device_id,
                                                            cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalMultilabelMarginLoss<float>(const float *input, const int64_t *target, bool *is_target,
                                                             const int64_t batch_size, int64_t class_num,
                                                             int64_t reduction, float *output,
                                                             const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalMultilabelMarginLoss<double>(const double *input, const int64_t *target,
                                                              bool *is_target, const int64_t batch_size,
                                                              int64_t class_num, int64_t reduction, double *output,
                                                              const uint32_t &device_id, cudaStream_t cuda_stream);
