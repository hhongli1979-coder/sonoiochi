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
 * limitations under the License
 */

#include "tril_triu_impl.cuh"

template <typename T>
__global__ void Triu(const void *in_data0, const void *in_data1, void *out_data, int64_t m, float p, int64_t b,  int64_t r0,
              int64_t r1, const uint32_t &device_id, cudaStream_t cuda_stream) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < b; pos += blockDim.x * gridDim.x) {
    int matrix_size = matrix_row * matrix_col;
    int row = pos % matrix_size / matrix_col;
    int col = pos % matrix_size % matrix_col;
    output[pos] = row + diagonal <= col ? input[pos] : static_cast<T>(0.0);
  }
  return;
}


template <typename T>
void CalCdist(const void *in_data0, const void *in_data1, void *out_data, int64_t m, float p, int64_t b,  int64_t r0,
              int64_t r1, const uint32_t &device_id, cudaStream_t cuda_stream) {
  Triu<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(in_data0, in_data1, out_data, m, p, b,
                                                                                  r0, r1);
  return;
}

template
CUDA_LIB_EXPORT void CalCdist<half>(const void *in_data0, const void *in_data1, void *out_data, int64_t m, float p,
                                    int64_t b,  int64_t r0,  int64_t r1, const uint32_t &device_id,
                                    cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalCdist<float>(const void *in_data0, const void *in_data1, void *out_data, int64_t m, float p,
                                     int64_t b,  int64_t r0,  int64_t r1, const uint32_t &device_id,
                                     cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalCdist<double>(const void *in_data0, const void *in_data1, void *out_data, int64_t m, float p,
                                      int64_t b,  int64_t r0,  int64_t r1, const uint32_t &device_id,
                                      cudaStream_t cuda_stream);