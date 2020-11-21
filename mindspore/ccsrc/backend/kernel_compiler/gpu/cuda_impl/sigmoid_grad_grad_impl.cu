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

#include "backend/kernel_compiler/gpu/cuda_impl/sigmoid_grad_grad_impl.cuh"
#include "runtime/device/gpu/cuda_common.h"

template <typename T>
__global__ void SigmoidGradGradKernel(const size_t size, const T *y_addr, const T *y_grad_addr,
									const T *dx_grad_addr, T *ddy_addr, T *d2x_addr) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < (size); pos += blockDim.x * gridDim.x) {
	  ddy_addr[pos] = dx_grad_addr[pos] * y_grad_addr[pos] * (1. - 2 * y_addr[pos]);
	  d2x_addr[pos] = dx_grad_addr[pos] * y_addr[pos] * (1. - y_addr[pos]);
  }
}

template <typename T>
__global__ void SigmoidGradGradKernel(const size_t size, const half *y_addr, const half *y_grad_addr,
									const half *dx_grad_addr, half *ddy_addr, half *d2x_addr) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < (size); pos += blockDim.x * gridDim.x) {
	  float y = __half2float(y_addr[pos]);
	  float y_grad = __half2float(y_grad_addr[pos]);
	  float dx_grad = __half2float(dx_grad_addr[pos]);
	  ddy_addr[pos] = __float2half(dx_grad * y_grad * (1. - 2 * y));
	  d2x_addr[pos] = __float2half(dx_grad * y * (1. - y));
  }
}

template <typename T>
void SigmoidGradGrad(const size_t size, const T *y_addr, const T *y_grad_addr, const T *dx_grad_addr,
					T *ddy_addr, T *d2x_addr, cudaStream_t cuda_stream) {
  SigmoidGradGradKernel<<<GET_BLOCKS(size), GET_THREADS, 0, cuda_stream>>>(
		  size, y_addr, y_grad_addr, dx_grad_addr, ddy_addr, d2x_addr);
  return;
}

template <>
void SigmoidGradGrad(const size_t size, const half *y_addr, const half *y_grad_addr,
					const half *dx_grad_addr, half *ddy_addr, half *d2x_addr, cudaStream_t cuda_stream) {
  SigmoidGradGradKernel<half><<<GET_BLOCKS(size), GET_THREADS, 0, cuda_stream>>>(
		  size, y_addr, y_grad_addr, dx_grad_addr, ddy_addr, d2x_addr);
  return;
}

template void SigmoidGradGrad(const size_t size, const float *y_addr, const float *y_grad_addr,
						const float *dx_grad_addr, float *ddy_addr, float *d2x_addr, cudaStream_t cuda_stream);
template void SigmoidGradGrad(const size_t size, const half *y_addr, const half *y_grad_addr,
						const half *dx_grad_addr, half *ddy_addr, half *d2x_addr, cudaStream_t cuda_stream);
