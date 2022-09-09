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

#include <math.h>
#include <complex.h>
#include "polar_impl.cuh"


template <typename T,typename S>
__global__ void Polar(const size_t size, const T *abs, const T *angle, const size_t matrix_row,
                    const size_t matrix_col, S *output) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < size; pos += blockDim.x * gridDim.x) {
    int matrix_size = matrix_row * matrix_col;
    int row = pos % matrix_size / matrix_col;
    int col = pos % matrix_size % matrix_col;
    T real = abs[col] * std::cos(angle[row]);
    T imag = abs[col] * std::sin(angle[row]);
    
    output[pos] = static_cast<S>(std::complex<T>(real, imag));
  }
  return;
}

template <typename T,typename S>
void CalPolar(const size_t size, const T *abs, const T *angle, const size_t matrix_row, const size_t matrix_col,
            T *output, const uint32_t &device_id, cudaStream_t cuda_stream) {
  Polar<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(size, abs, angle, matrix_row,
                                                                                 matrix_col, output);
  return;
}


template
CUDA_LIB_EXPORT void CalPolar<float>(const size_t size, const float *abs, const float *angle,
                                   const size_t matrix_row, const size_t matrix_col, float *output,
                                   const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalPolar<double>(const size_t size, const double *abs, const double *angle,
                                    const size_t matrix_row, const size_t matrix_col, double *output,
                                    const uint32_t &device_id, cudaStream_t cuda_stream);