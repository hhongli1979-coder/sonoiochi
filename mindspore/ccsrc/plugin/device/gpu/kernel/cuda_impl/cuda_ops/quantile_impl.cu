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

#include <cub/cub.cuh>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/quantile_impl.cuh"
#include "include/cuda_runtime.h"
#include "include/cuda_fp16.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/util.cuh"

constexpr int MULTIMARGIN_THREADS = 1024;

template <typename T>
__global__ void DoQuantile(const T *input, const T *q, T *out, T *sort, const int dim, const bool keepdim, const int x, const int y, const int z, const int q_num) {
        int i_start = threadIdx.x;
        int i_end = x * z;
        int i_step = blockDim.x;
        for (int i = i_start; i < i_end; i += i_step) {
                int start = static_cast<int>(i / z) * y * z + i % z;
                T iq = q[blockIdx.x];
                int iqy_int = static_cast<int>(iq * static_cast<T>(y - 1));
                T iqy_T = static_cast<T>(iq * static_cast<T>(y - 1));
                int step = z * iqy_int;
                int index =  start + step;
                out[blockIdx.x * (x * z) + i] = static_cast<T>(sort[index] + 
                (iqy_T - static_cast<T>(iqy_int)) * (sort[index + z] - sort[index]));
        }
}

template <typename T>
__global__ void DoSort(const T *input, const T *q, T *out, T *sort, const int dim, const bool keepdim, const int x, const int y, const int z, const int q_num) {
        int i_start = threadIdx.x;
        int i_end = x * z;
        int i_step = blockDim.x;
        for (int index = i_start; index < i_end; index += i_step) {
                int start = static_cast<int>(index / z) * y * z + index % z;
                for (int i = start; i < start + y * z; i += z){
                        sort[i] = input[i];
                }
                for (int i = 0; i < y * z; i += z){
                        for (int j = start; j < start + (y - 1) * z - i; j += z){
                                if(sort[j] > sort[j + z]){
                                        T temp = sort[j];
                                        sort[j] = sort[j + z];
                                        sort[j + z] = temp;
                                }
                        }
                }
        }
}

// namespace str
template <typename T>
CUDA_LIB_EXPORT void Quantile(const T *input, const T *q, T *out, T *sort, const int dim, const bool keepdim, const int x, const int y, const int z, const int q_num, const uint32_t &device_id, cudaStream_t cuda_stream) {
        int threads = MULTIMARGIN_THREADS;
        if (x * z < threads){
                threads = x * z;
        }
        DoSort<<<1, threads, 0, cuda_stream>>>(input, q, out, sort, dim, keepdim, x, y, z, q_num);
        DoQuantile<<<q_num, threads, 0, cuda_stream>>>(input, q, out, sort, dim, keepdim, x, y, z, q_num);
}

template CUDA_LIB_EXPORT void Quantile<float>(const float *input, const float *q, float *out, float *sort, const int dim, const bool keepdim, const int x, const int y, const int z, const int q_num, const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void Quantile<double>(const double *input, const double *q, double *out, double *sort, const int dim, const bool keepdim, const int x, const int y, const int z, const int q_num, const uint32_t &device_id, cudaStream_t cuda_stream);