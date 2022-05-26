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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/util.cuh"
#include "softmarginloss_impl.cuh"

template <typename T>
__global__ void LossInitKernel(T *loss) {
  loss[0] = static_cast<T>(0.);
}

__global__ void Reduce(float *loss, float *tmp_loss, const size_t input_size, const ReductionMode reduction) {
  if (reduction == ReductionMode::kMean) {
    MsAtomicDiv(tmp_loss, __int2float_rd(input_size));
    loss[0] = tmp_loss[0];
  } else if (reduction == ReductionMode::kSum) {
    loss[0] = tmp_loss[0];
  }
}

__global__ void Reduce(double *loss, double *tmp_loss, const size_t input_size, const ReductionMode reduction) {
  if (reduction == ReductionMode::kMean) {
    MsAtomicDiv(tmp_loss, __int2double_rn(input_size));
    loss[0] = tmp_loss[0];
  } else if (reduction == ReductionMode::kSum) {
    loss[0] = tmp_loss[0];
  }
}

__global__ void Reduce(half *loss, half *tmp_loss, const size_t input_size, const ReductionMode reduction) {
  if (reduction == ReductionMode::kMean) {
    MsAtomicDiv(tmp_loss, __int2half_rd(input_size));
    loss[0] = tmp_loss[0];
  } else if (reduction == ReductionMode::kSum) {
    loss[0] = tmp_loss[0];
  }
}

template <typename T>
__global__ void SoftMarginLoss(const T *prediction, const T *target, const size_t input_size,
                               const ReductionMode reduction, T *loss, T *tmp_loss) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < input_size; i += blockDim.x * gridDim.x) {
    loss[i] = log(static_cast<T>(1) + exp(-target[i] * prediction[i]));
    MsAtomicAdd(tmp_loss, loss[i]);
  }
  return;
}

template <>
__global__ void SoftMarginLoss(const half *prediction, const half *target, const size_t input_size,
                               const ReductionMode reduction, half *loss, half *tmp_loss) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < input_size; i += blockDim.x * gridDim.x) {
    loss[i] = hlog(__float2half(1) + hexp(-target[i] * prediction[i]));
    MsAtomicAdd(tmp_loss, loss[i]);
  }
  return;
}

template <typename T>
void CalSoftMarginLoss(const T *prediction, const T *target, const size_t input_size, const ReductionMode &reduction,
                       T *loss, T *tmp_loss, const uint32_t &device_id, cudaStream_t cuda_stream) {
  LossInitKernel<<<1, 1, 0, cuda_stream>>>(tmp_loss);
  SoftMarginLoss<<<CUDA_BLOCKS(device_id, input_size), CUDA_THREADS(device_id), 0, cuda_stream>>>(
    prediction, target, input_size, reduction, loss, tmp_loss);
  Reduce<<<1, 1, 0, cuda_stream>>>(loss, tmp_loss, input_size, reduction);
  return;
}

template CUDA_LIB_EXPORT void CalSoftMarginLoss(const float *prediction, const float *target, const size_t input_size,
                                                const ReductionMode &reduction, float *loss, float *tmp_loss,
                                                const uint32_t &device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalSoftMarginLoss(const half *prediction, const half *target, const size_t input_size,
                                                const ReductionMode &reduction, half *loss, half *tmp_loss,
                                                const uint32_t &device_id, cudaStream_t cuda_stream);

template CUDA_LIB_EXPORT void CalSoftMarginLoss(const double *prediction, const double *target, const size_t input_size,
                                                const ReductionMode &reduction, double *loss, double *tmp_loss,
                                                const uint32_t &device_id, cudaStream_t cuda_stream);
