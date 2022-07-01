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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/multilabel_margin_loss_grad_impl.cuh"
#include "include/cuda_fp16.h"
#include "mindapi/base/types.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/util.cuh"

template <typename T>
__global__ void MultilabelMarginLossGradZeroKernel(const T *input_grad, const T *input, const int64_t *target,
                                                   const bool *is_target, int *breakidx, const int batch_size,
                                                   const int class_num, const int64_t reduction, T *output_grad) {
  T zero = 0;
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < batch_size * class_num; pos += gridDim.x * blockDim.x) {
    output_grad[pos] = zero;
  }
  return;
}

template <typename T>
__global__ void MultilabelMarginLossGradPreHandleKernel(const T *input_grad, const T *input, const int64_t *target,
                                                        const bool *is_target, int *breakidx, const int batch_size,
                                                        const int class_num, const int64_t reduction, T *output_grad) {
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < batch_size; pos += gridDim.x * blockDim.x) {
    // get bid
    int bid = pos;
    const int64_t *target_b = target + bid * class_num;

    // get breakidx and zero output_grad
    for (int dt = 0; dt < class_num; dt++) {
      int64_t cidx = target_b[dt];
      if (cidx < 0) {
        breakidx[bid] = dt;
        break;
      }
    }
  }
  return;
}

template <typename T>
__global__ void MultilabelMarginLossGradKernel(const T *input_grad, const T *input, const int64_t *target,
                                               const bool *is_target, int *breakidx, const int batch_size,
                                               const int class_num, const int64_t reduction, T *output_grad) {
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < batch_size * class_num; pos += gridDim.x * blockDim.x) {
    int bid = pos / class_num % batch_size;
    int tid = pos % class_num;
    T g = reduction == 1 ? 1.0 / (batch_size * class_num) : 1.0 / class_num;

    const T *input_b = input + bid * class_num;
    const bool *is_target_b = is_target + bid * class_num;
    const int64_t *target_b = target + bid * class_num;
    T *output_grad_b = output_grad + bid * class_num;

    int64_t cidx = target_b[tid];
    if (tid < breakidx[bid]) {
      T input_tgt = input_b[cidx];
      for (int dt = 0; dt < class_num; dt++) {
        if (is_target_b[dt] == false) {
          T z = 1 - input_tgt + input_b[dt];
          if (z > 0) {
            MsAtomicAdd(output_grad_b + cidx, -1 * g);
            MsAtomicAdd(output_grad_b + dt, g);
          }
        }
      }
    }
  }
  return;
}

template <typename T>
__global__ void MultilabelMarginLossGradUpdateKernel(const T *input_grad, const T *input, const int64_t *target,
                                                     const bool *is_target, int *breakidx, const int batch_size,
                                                     const int class_num, const int64_t reduction, T *output_grad) {
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < batch_size * class_num; pos += gridDim.x * blockDim.x) {
    int bid = pos / class_num % batch_size;
    int tid = pos % class_num;
    T *output_grad_b = output_grad + bid * class_num;
    int grad_tid_idx = reduction == 0 ? bid : 0;
    output_grad_b[tid] *= input_grad[grad_tid_idx];
  }
  return;
}

template <>
__global__ void MultilabelMarginLossGradZeroKernel(const half *input_grad, const half *input, const int64_t *target,
                                                   const bool *is_target, int *breakidx, const int batch_size,
                                                   const int class_num, const int64_t reduction, half *output_grad) {
  half zero = 0;
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < batch_size * class_num; pos += gridDim.x * blockDim.x) {
    output_grad[pos] = zero;
  }
  return;
}

template <>
__global__ void MultilabelMarginLossGradPreHandleKernel(const half *input_grad, const half *input,
                                                        const int64_t *target, const bool *is_target, int *breakidx,
                                                        const int batch_size, const int class_num,
                                                        const int64_t reduction, half *output_grad) {
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < batch_size; pos += gridDim.x * blockDim.x) {
    // get bid
    int bid = pos;
    half *output_grad_b = output_grad + bid * class_num;
    const int64_t *target_b = target + bid * class_num;

    // zero output_grad
    for (int dt = 0; dt < class_num; dt++) {
      output_grad_b[dt] = 0;
    }

    // get breakidx and zero output_grad
    for (int dt = 0; dt < class_num; dt++) {
      int64_t cidx = target_b[dt];
      if (cidx < 0) {
        breakidx[bid] = dt;
        break;
      }
    }
  }
  return;
}

template <>
__global__ void MultilabelMarginLossGradKernel(const half *input_grad, const half *input, const int64_t *target,
                                               const bool *is_target, int *breakidx, const int batch_size,
                                               const int class_num, const int64_t reduction, half *output_grad) {
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < batch_size * class_num; pos += gridDim.x * blockDim.x) {
    int bid = pos / class_num % batch_size;
    int tid = pos % class_num;
    float g_f = reduction == 1 ? 1.0 / (batch_size * class_num) : 1.0 / class_num;
    half g = __float2half(g_f);

    const half *input_b = input + bid * class_num;
    const bool *is_target_b = is_target + bid * class_num;
    const int64_t *target_b = target + bid * class_num;
    half *output_grad_b = output_grad + bid * class_num;

    int64_t cidx = target_b[tid];
    if (tid < breakidx[bid]) {
      float input_tgt = __half2float(input_b[cidx]);
      for (int dt = 0; dt < class_num; dt++) {
        if (is_target_b[dt] == false) {
          float z = 1 - input_tgt + __half2float(input_b[dt]);
          if (z > 0.0) {
            MsAtomicAdd(output_grad_b + cidx, __float2half(-1) * g);
            MsAtomicAdd(output_grad_b + dt, g);
          }
        }
      }
    }
  }
  return;
}

template <>
__global__ void MultilabelMarginLossGradUpdateKernel(const half *input_grad, const half *input, const int64_t *target,
                                                     const bool *is_target, int *breakidx, const int batch_size,
                                                     const int class_num, const int64_t reduction, half *output_grad) {
  for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < batch_size * class_num; pos += gridDim.x * blockDim.x) {
    int bid = pos / class_num % batch_size;
    int tid = pos % class_num;
    half *output_grad_b = output_grad + bid * class_num;
    int grad_tid_idx = reduction == 0 ? bid : 0;
    output_grad_b[tid] *= input_grad[grad_tid_idx];
  }
  return;
}

template <typename T>
void CalMultilabelMarginLossGrad(const T *input_grad, const T *input, const int64_t *target, bool *is_target,
                                 int *breakidx, const int batch_size, int class_num, int64_t reduction, T *output_grad,
                                 const uint32_t &device_id, cudaStream_t cuda_stream) {
  MultilabelMarginLossGradZeroKernel<<<CUDA_BLOCKS(device_id, batch_size * class_num), CUDA_THREADS(device_id), 0,
                                       cuda_stream>>>(input_grad, input, target, is_target, breakidx, batch_size,
                                                      class_num, reduction, output_grad);
  MultilabelMarginLossGradPreHandleKernel<<<CUDA_BLOCKS(device_id, batch_size), CUDA_THREADS(device_id), 0,
                                            cuda_stream>>>(input_grad, input, target, is_target, breakidx, batch_size,
                                                           class_num, reduction, output_grad);

  MultilabelMarginLossGradKernel<<<CUDA_BLOCKS(device_id, batch_size * class_num), CUDA_THREADS(device_id), 0,
                                   cuda_stream>>>(input_grad, input, target, is_target, breakidx, batch_size, class_num,
                                                  reduction, output_grad);

  MultilabelMarginLossGradUpdateKernel<<<CUDA_BLOCKS(device_id, batch_size * class_num), CUDA_THREADS(device_id), 0,
                                         cuda_stream>>>(input_grad, input, target, is_target, breakidx, batch_size,
                                                        class_num, reduction, output_grad);

  return;
}

template CUDA_LIB_EXPORT void CalMultilabelMarginLossGrad<half>(const half *input_grad, const half *input,
                                                                const int64_t *target, bool *is_target, int *breakidx,
                                                                const int batch_size, int class_num, int64_t reduction,
                                                                half *output_grad, const uint32_t &device_id,
                                                                cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalMultilabelMarginLossGrad<float>(const float *input_grad, const float *input,
                                                                 const int64_t *target, bool *is_target, int *breakidx,
                                                                 const int batch_size, int class_num, int64_t reduction,
                                                                 float *output_grad, const uint32_t &device_id,
                                                                 cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalMultilabelMarginLossGrad<double>(const double *input_grad, const double *input,
                                                                  const int64_t *target, bool *is_target, int *breakidx,
                                                                  const int batch_size, int class_num,
                                                                  int64_t reduction, double *output_grad,
                                                                  const uint32_t &device_id, cudaStream_t cuda_stream);
