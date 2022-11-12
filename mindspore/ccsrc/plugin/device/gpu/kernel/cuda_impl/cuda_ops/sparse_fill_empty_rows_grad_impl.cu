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

#include "sparse_fill_empty_rows_grad_impl.cuh"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/complex.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/util.cuh"
template <typename T>
__device__ void FillGradAtomicAdd(T *address, T val) {
  MsAtomicAdd(address, val);
}

template <>
__device__ void FillGradAtomicAdd(Complex<float> *address, Complex<float> val) {
  float *realAddr = reinterpret_cast<float *>(address);
  MsAtomicAdd(realAddr, val.real());
  MsAtomicAdd(realAddr + 1, val.imag());
}

template <>
__device__ void FillGradAtomicAdd(Complex<double> *address, Complex<double> val) {
  double *realAddr = reinterpret_cast<double *>(address);
  MsAtomicAdd(realAddr, val.real());
  MsAtomicAdd(realAddr + 1, val.imag());
}

template <typename T>
__device__ void FillGradAtomicSub(T *address, T val) {
  MsAtomicSub(address, val);
}

template <>
__device__ void FillGradAtomicSub(Complex<float> *address, Complex<float> val) {
  float *realAddr = reinterpret_cast<float *>(address);
  MsAtomicSub(realAddr, val.real());
  MsAtomicSub(realAddr + 1, val.imag());
}

template <>
__device__ __forceinline__ void FillGradAtomicSub(Complex<double> *address, Complex<double> val) {
  double *realAddr = reinterpret_cast<double *>(address);
  MsAtomicSub(realAddr, val.real());
  MsAtomicSub(realAddr + 1, val.imag());
}
template <typename T>
__global__ void GradCmp(const size_t map_num, const size_t values_num, const int64_t *reverse_map, const T *grad_values,
                        T *d_values, T *d_default_value) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < values_num; pos += blockDim.x * gridDim.x) {
    if (pos < map_num) {
      d_values[pos] = grad_values[reverse_map[pos]];
      MsAtomicAdd(d_default_value, grad_values[pos]);
      MsAtomicSub(d_default_value, grad_values[reverse_map[pos]]);
    } else {
      MsAtomicAdd(d_default_value, grad_values[pos]);
    }
  }
  return;
}

template <typename T>
void CalFillRowsGrad(const size_t map_num, const size_t values_num, const int64_t *reverse_map, const T *grad_values,
                     T *d_values, T *d_default_value, const uint32_t &device_id, cudaStream_t cuda_stream) {
  GradCmp<<<CUDA_BLOCKS(device_id, values_num), GET_THREADS, 0, cuda_stream>>>(map_num, values_num, reverse_map,
                                                                               grad_values, d_values, d_default_value);
  return;
}

template <>
__global__ void GradCmp(const size_t map_num, const size_t values_num, const int64_t *reverse_map,
                        const Complex<double> *grad_values, Complex<double> *d_values,
                        Complex<double> *d_default_value) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < values_num; pos += blockDim.x * gridDim.x) {
    if (pos < map_num) {
      FillGradAtomicAdd(d_default_value, grad_values[pos]);
      FillGradAtomicSub(d_default_value, grad_values[reverse_map[pos]]);
      d_values[pos] = grad_values[reverse_map[pos]];
    } else {
      FillGradAtomicAdd(d_default_value, grad_values[pos]);
    }
  }
  return;
}

template <>
__global__ void GradCmp(const size_t map_num, const size_t values_num, const int64_t *reverse_map,
                        const Complex<float> *grad_values, Complex<float> *d_values, Complex<float> *d_default_value) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < values_num; pos += blockDim.x * gridDim.x) {
    if (pos < map_num) {
      FillGradAtomicAdd(d_default_value, grad_values[pos]);
      FillGradAtomicSub(d_default_value, grad_values[reverse_map[pos]]);
      d_values[pos] = grad_values[reverse_map[pos]];
    } else {
      FillGradAtomicAdd(d_default_value, grad_values[pos]);
    }
  }
  return;
}

template <>
void CalFillRowsGrad(const size_t map_num, const size_t values_num, const int64_t *reverse_map,
                     const Complex<float> *grad_values, Complex<float> *d_values, Complex<float> *d_default_value,
                     const uint32_t &device_id, cudaStream_t cuda_stream) {
  GradCmp<<<CUDA_BLOCKS(device_id, values_num + map_num), GET_THREADS, 0, cuda_stream>>>(
    map_num, values_num, reverse_map, grad_values, d_values, d_default_value);
  return;
}

template <>
void CalFillRowsGrad(const size_t map_num, const size_t values_num, const int64_t *reverse_map,
                     const Complex<double> *grad_values, Complex<double> *d_values, Complex<double> *d_default_value,
                     const uint32_t &device_id, cudaStream_t cuda_stream) {
  GradCmp<<<CUDA_BLOCKS(device_id, values_num), GET_THREADS, 0, cuda_stream>>>(map_num, values_num, reverse_map,
                                                                               grad_values, d_values, d_default_value);
  return;
}

template CUDA_LIB_EXPORT void CalFillRowsGrad<uint8_t>(const size_t map_num, const size_t values_num,
                                                       const int64_t *reverse_map, const uint8_t *grad_values,
                                                       uint8_t *d_values, uint8_t *d_default_value,
                                                       const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalFillRowsGrad<int8_t>(const size_t map_num, const size_t values_num,
                                                      const int64_t *reverse_map, const int8_t *grad_values,
                                                      int8_t *d_values, int8_t *d_default_value,
                                                      const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalFillRowsGrad<int16_t>(const size_t map_num, const size_t values_num,
                                                       const int64_t *reverse_map, const int16_t *grad_values,
                                                       int16_t *d_values, int16_t *d_default_value,
                                                       const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalFillRowsGrad<uint16_t>(const size_t map_num, const size_t values_num,
                                                        const int64_t *reverse_map, const uint16_t *grad_values,
                                                        uint16_t *d_values, uint16_t *d_default_value,
                                                        const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalFillRowsGrad<int>(const size_t map_num, const size_t values_num,
                                                   const int64_t *reverse_map, const int *grad_values, int *d_values,
                                                   int *d_default_value, const uint32_t &device_id,
                                                   cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalFillRowsGrad<int64_t>(const size_t map_num, const size_t values_num,
                                                       const int64_t *reverse_map, const int64_t *grad_values,
                                                       int64_t *d_values, int64_t *d_default_value,
                                                       const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalFillRowsGrad<half>(const size_t map_num, const size_t values_num,
                                                    const int64_t *reverse_map, const half *grad_values, half *d_values,
                                                    half *d_default_value, const uint32_t &device_id,
                                                    cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalFillRowsGrad<float>(const size_t map_num, const size_t values_num,
                                                     const int64_t *reverse_map, const float *grad_values,
                                                     float *d_values, float *d_default_value, const uint32_t &device_id,
                                                     cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalFillRowsGrad<double>(const size_t map_num, const size_t values_num,
                                                      const int64_t *reverse_map, const double *grad_values,
                                                      double *d_values, double *d_default_value,
                                                      const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalFillRowsGrad<Complex<float>>(const size_t map_num, const size_t values_num,
                                                              const int64_t *reverse_map,
                                                              const Complex<float> *grad_values,
                                                              Complex<float> *d_values, Complex<float> *d_default_value,
                                                              const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalFillRowsGrad<Complex<double>>(
  const size_t map_num, const size_t values_num, const int64_t *reverse_map, const Complex<double> *grad_values,
  Complex<double> *d_values, Complex<double> *d_default_value, const uint32_t &device_id, cudaStream_t cuda_stream);
