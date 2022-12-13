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
#include "cross_impl.cuh"
template <typename T>
using Complex = mindspore::utils::Complex<T>;

template <typename T>
__global__ void Cross(const size_t size, T *output, const T *x1, const T *x2, const int strides, int64_t *offsets) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < size; pos += blockDim.x * gridDim.x) {
    T *out_row = output + offsets[pos];
    const T *x1_row = x1 + offsets[pos];
    const T *x2_row = x2 + offsets[pos];
    out_row[0] = (x1_row[strides] * x2_row[strides + strides] - x1_row[strides + strides] * x2_row[strides]);
    out_row[strides] = (x1_row[strides + strides] * x2_row[0] - x1_row[0] * x2_row[strides + strides]);
    out_row[strides + strides] = (x1_row[0] * x2_row[strides] - x1_row[strides] * x2_row[0]);
  }
  return;
}

template <>
__global__ void Cross(const size_t size, Complex<float> *output, const Complex<float> *x1, const Complex<float> *x2,
                      const int strides, int64_t *offsets) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < size; pos += blockDim.x * gridDim.x) {
    Complex<float> *out_row = output + offsets[pos];
    const Complex<float> *x1_row = x1 + offsets[pos];
    const Complex<float> *x2_row = x2 + offsets[pos];
    out_row[0].real((x1_row[strides].real() * x2_row[strides + strides].real() -
                     x1_row[strides].imag() * x2_row[strides + strides].imag()) -
                    (x1_row[strides + strides].real() * x2_row[strides].real() -
                     x1_row[strides + strides].imag() * x2_row[strides].imag()));
    out_row[0].imag((x1_row[strides].real() * x2_row[strides + strides].imag() +
                     x1_row[strides].imag() * x2_row[strides + strides].real()) -
                    (x1_row[strides + strides].real() * x2_row[strides].imag() +
                     x1_row[strides + strides].imag() * x2_row[strides].real()));
    out_row[strides].real(
      (x1_row[strides + strides].real() * x2_row[0].real() - x1_row[strides + strides].imag() * x2_row[0].imag()) -
      (x1_row[0].real() * x2_row[strides + strides].real() - x1_row[0].imag() * x2_row[strides + strides].imag()));
    out_row[strides].imag(
      (x1_row[strides + strides].real() * x2_row[0].imag() + x1_row[strides + strides].imag() * x2_row[0].real()) -
      (x1_row[0].real() * x2_row[strides + strides].imag() + x1_row[0].imag() * x2_row[strides + strides].real()));
    out_row[strides + strides].real(
      (x1_row[0].real() * x2_row[strides].real() - x1_row[0].imag() * x2_row[strides].imag()) -
      (x1_row[strides].real() * x2_row[0].real() - x1_row[strides].imag() * x2_row[0].imag()));
    out_row[strides + strides].imag(
      (x1_row[0].real() * x2_row[strides].imag() + x1_row[0].imag() * x2_row[strides].real()) -
      (x1_row[strides].real() * x2_row[0].imag() + x1_row[strides].imag() * x2_row[0].real()));
  }
  return;
}

template <>
__global__ void Cross(const size_t size, Complex<double> *output, const Complex<double> *x1, const Complex<double> *x2,
                      const int strides, int64_t *offsets) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < size; pos += blockDim.x * gridDim.x) {
    Complex<double> *out_row = output + offsets[pos];
    const Complex<double> *x1_row = x1 + offsets[pos];
    const Complex<double> *x2_row = x2 + offsets[pos];
    out_row[0].real((x1_row[strides].real() * x2_row[strides + strides].real() -
                     x1_row[strides].imag() * x2_row[strides + strides].imag()) -
                    (x1_row[strides + strides].real() * x2_row[strides].real() -
                     x1_row[strides + strides].imag() * x2_row[strides].imag()));
    out_row[0].imag((x1_row[strides].real() * x2_row[strides + strides].imag() +
                     x1_row[strides].imag() * x2_row[strides + strides].real()) -
                    (x1_row[strides + strides].real() * x2_row[strides].imag() +
                     x1_row[strides + strides].imag() * x2_row[strides].real()));
    out_row[strides].real(
      (x1_row[strides + strides].real() * x2_row[0].real() - x1_row[strides + strides].imag() * x2_row[0].imag()) -
      (x1_row[0].real() * x2_row[strides + strides].real() - x1_row[0].imag() * x2_row[strides + strides].imag()));
    out_row[strides].imag(
      (x1_row[strides + strides].real() * x2_row[0].imag() + x1_row[strides + strides].imag() * x2_row[0].real()) -
      (x1_row[0].real() * x2_row[strides + strides].imag() + x1_row[0].imag() * x2_row[strides + strides].real()));
    out_row[strides + strides].real(
      (x1_row[0].real() * x2_row[strides].real() - x1_row[0].imag() * x2_row[strides].imag()) -
      (x1_row[strides].real() * x2_row[0].real() - x1_row[strides].imag() * x2_row[0].imag()));
    out_row[strides + strides].imag(
      (x1_row[0].real() * x2_row[strides].imag() + x1_row[0].imag() * x2_row[strides].real()) -
      (x1_row[strides].real() * x2_row[0].imag() + x1_row[strides].imag() * x2_row[0].real()));
  }
  return;
}

template <typename T>
void CalCross(const size_t size, T *output, const T *x1, const T *x2, const int strides, int64_t *offsets,
              const uint32_t &device_id, cudaStream_t cuda_stream) {
  Cross<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(size, output, x1, x2, strides,
                                                                                   offsets);
  return;
}

template CUDA_LIB_EXPORT void CalCross<float>(const size_t size, float *output, const float *x1, const float *x2,
                                              const int strides, int64_t *offsets, const uint32_t &device_id,
                                              cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalCross<double>(const size_t size, double *output, const double *x1, const double *x2,
                                               const int strides, int64_t *offsets, const uint32_t &device_id,
                                               cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalCross<half>(const size_t size, half *output, const half *x1, const half *x2,
                                             const int strides, int64_t *offsets, const uint32_t &device_id,
                                             cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalCross<Complex<float>>(const size_t size, Complex<float> *output,
                                                       const Complex<float> *x1, const Complex<float> *x2,
                                                       const int strides, int64_t *offsets, const uint32_t &device_id,
                                                       cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalCross<Complex<double>>(const size_t size, Complex<double> *output,
                                                        const Complex<double> *x1, const Complex<double> *x2,
                                                        const int strides, int64_t *offsets, const uint32_t &device_id,
                                                        cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalCross<int8_t>(const size_t size, int8_t *output, const int8_t *x1, const int8_t *x2,
                                               const int strides, int64_t *offsets, const uint32_t &device_id,
                                               cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalCross<int16_t>(const size_t size, int16_t *output, const int16_t *x1,
                                                const int16_t *x2, const int strides, int64_t *offsets,
                                                const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalCross<int32_t>(const size_t size, int32_t *output, const int32_t *x1,
                                                const int32_t *x2, const int strides, int64_t *offsets,
                                                const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalCross<int64_t>(const size_t size, int64_t *output, const int64_t *x1,
                                                const int64_t *x2, const int strides, int64_t *offsets,
                                                const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalCross<uint8_t>(const size_t size, uint8_t *output, const uint8_t *x1,
                                                const uint8_t *x2, const int strides, int64_t *offsets,
                                                const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalCross<uint16_t>(const size_t size, uint16_t *output, const uint16_t *x1,
                                                 const uint16_t *x2, const int strides, int64_t *offsets,
                                                 const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalCross<uint32_t>(const size_t size, uint32_t *output, const uint32_t *x1,
                                                 const uint32_t *x2, const int strides, int64_t *offsets,
                                                 const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalCross<uint64_t>(const size_t size, uint64_t *output, const uint64_t *x1,
                                                 const uint64_t *x2, const int strides, int64_t *offsets,
                                                 const uint32_t &device_id, cudaStream_t cuda_stream);
