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

 #include <iostream>
 #include "kernel/gpu/cuda_impl/sgd_impl.cuh"
 #include "device/gpu/cuda_common.h"

 template <typename T>
 __global__ void RmsPropKernel(const T* learning_rate, const T decay, const T momentum, const T epsilon, T* variable,
                               T* mean_square, T*moment, T* gradients, const size_t size) {
   for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < (size); i += blockDim.x * gridDim.x)  {
     mean_square[i] = decay * mean_square[i] + (1.0 - decay) * gradients[i] * gradients[i];
     moment[i] = momentum * moment[i] + learning_rate[0] * rsqrt(mean_square[i] + epsilon) * gradients[i];
     variable[i] -= moment[i];
   }
 }

 template <typename T>
 void RmsProp(const T* learning_rate, const T decay, const T momentum, const T epsilon,
              T* variable, T* mean_square, T* moment, T* gradients, const size_t size, cudaStream_t cuda_stream) {
   RmsPropKernel<<<GET_BLOCKS(size), GET_THREADS, 0, cuda_stream>>>(learning_rate, decay, momentum, epsilon,
                                                                    variable, mean_square, moment, gradients, size);
 }

 template <typename T>
 __global__ void SGDKernel(
  const int size,
  const T dampening,
  const T weight_decay,
  const bool nesterov,
  const T *grad,
  const T *momentum,
  const T *lr,
  T *param,
  T *accum,
  T *stat) {
   for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (size); i += blockDim.x * gridDim.x) {
      if (weight_decay == static_cast<T>(0)) {
        grad[i] = grad[i] + param[i] * weight_decay[0];
      }

      T accum_t = accum[i] * momentum[0] * grad_damp;
      if (dampening != static_cast<T>(0)) {
        accum_t = accum_t - grad[i] * (1 - stat[i]) * dampening;
      }

      if (nesterov) {
        T parameter_delta = grad[i] * lr[0] + accum_t * momentum[0] * lr[0];
        param[i] = param[i] - parameter_delta;
      }
      else {
        T parameter_delta = accum_t * lr[0];
        param[i] = param[i] - parameter_delta;
      }
   }
 }

 template <typename T>
 void SGD(const int size,
         const T dampening,
         const T weight_decay,
         const bool nesterov,
         const T *grad,
         const T *momentum,
         const T *lr,
         T *param,
         T *accum,
         T *stat, cudaStream_t cuda_stream) {
  SGDKernel<<<GET_BLOCKS(size), GET_THREADS, 0, cuda_stream>>>
      (size,
        dampening,
        weight_decay,
        nesterov,
        grad,
        momentum,
        lr,
        param,
        accum,
        stat
      );
 }

 template
 void SGD(const float dampening,
         const float weight_decay,
         const bool nesterov,
         const float *lr,
         const float *momentum,
         const float *param,
         const float *grad,
         const float *accum,
         const float *stat, cudaStream_t cuda_stream);