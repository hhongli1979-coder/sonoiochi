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

#include "include/cuda_fp16.h"
#include <vector>
#include "addcdiv_impl.cuh"

// Broadcast comparison
__device__ __forceinline__ int64_t Index(const int64_t &index, const int64_t &dim) { return dim == 1 ? 0 : index; }

template <typename T>
__global__ void Addcdiv(const int64_t l0, const int64_t l1, const int64_t l2, const int64_t l3, const int64_t l4,
                        const int64_t l5, const int64_t l6,

                        const int64_t r0, const int64_t r1, const int64_t r2, const int64_t r3, const int64_t r4,
                        const int64_t r5, const int64_t r6,

                        const int64_t u0, const int64_t u1, const int64_t u2, const int64_t u3, const int64_t u4,
                        const int64_t u5, const int64_t u6,

                        const int64_t d0, const int64_t d1, const int64_t d2, const int64_t d3, const int64_t d4,
                        const int64_t d5, const int64_t d6,

                        const T *input_data, const T *x1, const T *x2, const T *value, T *output) {
  for (int64_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < d0 * d1 * d2 * d3 * d4 * d5 * d6;
       pos += blockDim.x * gridDim.x) {
    int64_t i = pos / (d1 * d2 * d3 * d4 * d5 * d6) % d0;
    int64_t j = pos / (d2 * d3 * d4 * d5 * d6) % d1;
    int64_t k = pos / (d3 * d4 * d5 * d6) % d2;
    int64_t l = pos / (d4 * d5 * d6) % d3;
    int64_t m = pos / (d5 * d6) % d4;
    int64_t n = pos / d6 % d5;
    int64_t o = pos % d6;

    int64_t l_index = Index(i, l0) * l1 * l2 * l3 * l4 * l5 * l6;
    l_index += Index(j, l1) * l2 * l3 * l4 * l5 * l6;
    l_index += Index(k, l2) * l3 * l4 * l5 * l6;
    l_index += Index(l, l3) * l4 * l5 * l6;
    l_index += Index(m, l4) * l5 * l6;
    l_index += Index(n, l5) * l6;
    l_index += Index(o, l6);
    int64_t r_index = Index(i, r0) * r1 * r2 * r3 * r4 * r5 * r6;
    r_index += Index(j, r1) * r2 * r3 * r4 * r5 * r6;
    r_index += Index(k, r2) * r3 * r4 * r5 * r6;
    r_index += Index(l, r3) * r4 * r5 * r6;
    r_index += Index(m, r4) * r5 * r6;
    r_index += Index(n, r5) * r6;
    r_index += Index(o, r6);
    int64_t u_index = Index(i, u0) * u1 * u2 * u3 * u4 * u5 * u6;
    u_index += Index(j, u1) * u2 * u3 * u4 * u5 * u6;
    u_index += Index(k, u2) * u3 * u4 * u5 * u6;
    u_index += Index(l, u3) * u4 * u5 * u6;
    u_index += Index(m, u4) * u5 * u6;
    u_index += Index(n, u5) * u6;
    u_index += Index(o, u6);

    output[pos] = input_data[l_index] + (*value) * (x1[r_index] / x2[u_index]);
  }
}

template <typename T>
void CalAddcdiv(const std::vector<int64_t> &input_data_dims, const std::vector<int64_t> &x1_dims,
                const std::vector<int64_t> &x2_dims, const std::vector<int64_t> &output_dims, const T *input_data,
                const T *x1, const T *x2, const T *value, T *output, const uint32_t &device_id, cudaStream_t stream) {
  int64_t size = 1;
  for (auto d : output_dims) {
    size *= d;
  }

  Addcdiv<<<(size + 255) / 256, 256, 0, stream>>>(
    input_data_dims[0], input_data_dims[1], input_data_dims[2], input_data_dims[3], input_data_dims[4],
    input_data_dims[5], input_data_dims[6], x1_dims[0], x1_dims[1], x1_dims[2], x1_dims[3], x1_dims[4], x1_dims[5],
    x1_dims[6], x2_dims[0], x2_dims[1], x2_dims[2], x2_dims[3], x2_dims[4], x2_dims[5], x2_dims[6], output_dims[0],
    output_dims[1], output_dims[2], output_dims[3], output_dims[4], output_dims[5], output_dims[6], input_data, x1, x2,
    value, output);
}

template CUDA_LIB_EXPORT void CalAddcdiv<half>(const std::vector<int64_t> &input_data_dims,
                                               const std::vector<int64_t> &x1_dims, const std::vector<int64_t> &x2_dims,
                                               const std::vector<int64_t> &output_dims, const half *input_data,
                                               const half *x1, const half *x2, const half *value, half *output,
                                               const uint32_t &device_id, cudaStream_t stream);

template CUDA_LIB_EXPORT void CalAddcdiv<float>(const std::vector<int64_t> &input_data_dims,
                                                const std::vector<int64_t> &x1_dims,
                                                const std::vector<int64_t> &x2_dims,
                                                const std::vector<int64_t> &output_dims, const float *input_data,
                                                const float *x1, const float *x2, const float *value, float *output,
                                                const uint32_t &device_id, cudaStream_t stream);

template CUDA_LIB_EXPORT void CalAddcdiv<double>(const std::vector<int64_t> &input_data_dims,
                                                 const std::vector<int64_t> &x1_dims,
                                                 const std::vector<int64_t> &x2_dims,
                                                 const std::vector<int64_t> &output_dims, const double *input_data,
                                                 const double *x1, const double *x2, const double *y, double *output,
                                                 const uint32_t &device_id, cudaStream_t stream);
