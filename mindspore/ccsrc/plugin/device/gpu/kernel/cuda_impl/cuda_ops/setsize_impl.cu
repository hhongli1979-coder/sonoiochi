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

#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/setsize_impl.cuh"
#include <stdio.h>
#include <stdint.h>
#include <include/cuda_runtime.h>
#include <curand_kernel.h>
#include <thrust/scan.h>
#include <thrust/unique.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/adjacent_difference.h>
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>
#include <thrust/copy.h>
#include <algorithm>
#include "include/cuda_fp16.h"

__global__ void CalRowsKernel(int64_t *index_val, size_t index_num, size_t index_len, int64_t *dense_stride,
                              int32_t *count) {
  for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < index_num; idx += gridDim.x * blockDim.x) {
    int32_t cur_id = 0;
    for (size_t j = 0; j < index_len - 1; ++j) {
        cur_id += index_val[idx * index_len + j] * dense_stride[j];
    }
    atomicAdd(&count[cur_id], 1);
  }
}

template<typename T>
void CalSetSizeInts(int64_t * indices_t, size_t vals_num, size_t dims, int64_t *kernel_strides,
                    const uint32_t &device_id, cudaStream_t cuda_stream, T* vals, int32_t* output,
                    size_t output_size, int32_t* count) {
  CalRowsKernel<<<CUDA_BLOCKS(device_id, vals_num), CUDA_THREADS(device_id), 0,
                  cuda_stream>>>(indices_t, vals_num, dims, kernel_strides, count);
  thrust::host_vector<int32_t> presum_count_host(output_size + 1);
  thrust::host_vector<int32_t> count_host(output_size);
  thrust::host_vector<int32_t> tem_out(output_size);
  cudaMemcpyAsync(count_host.data(), count,  output_size * sizeof(int32_t), cudaMemcpyDeviceToHost, cuda_stream);
  cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(cuda_stream));
  thrust::exclusive_scan(count_host.begin(),
                         count_host.begin() + output_size + 1,
                         presum_count_host.begin());
  for (size_t idx = 0; idx < output_size; ++idx) {
    auto policy = thrust::cuda::par.on(cuda_stream);
    thrust::device_ptr<T> output_end;
    thrust::sort(thrust::device,
                 thrust::device_pointer_cast(vals) + presum_count_host[idx],
                 thrust::device_pointer_cast(vals) + presum_count_host[idx + 1]);
    output_end = thrust::unique(policy,
                                thrust::device_pointer_cast(vals) + presum_count_host[idx],
                                thrust::device_pointer_cast(vals) + presum_count_host[idx + 1]);
    tem_out[idx] = thrust::distance(thrust::device_pointer_cast(vals) + presum_count_host[idx], output_end);
  }
  cudaMemcpyAsync(output, tem_out.data(), output_size * sizeof(int32_t), cudaMemcpyHostToDevice, cuda_stream);
  return;
}

template CUDA_LIB_EXPORT void CalSetSizeInts<int64_t>(int64_t *indices_t, size_t vals_num, size_t dims,
                                                      int64_t *kernel_strides, const uint32_t &device_id,
                                                      cudaStream_t cuda_stream, int64_t *vals, int32_t *output,
                                                      size_t output_size, int32_t *count);

template CUDA_LIB_EXPORT void CalSetSizeInts<int32_t>(int64_t *indices_t, size_t vals_num, size_t dims,
                                                      int64_t *kernel_strides, const uint32_t &device_id,
                                                      cudaStream_t cuda_stream, int32_t* vals, int32_t* output,
                                                      size_t output_size, int32_t* count);

template CUDA_LIB_EXPORT void CalSetSizeInts<int16_t>(int64_t *indices_t, size_t vals_num, size_t dims,
                                                      int64_t *kernel_strides, const uint32_t &device_id,
                                                      cudaStream_t cuda_stream, int16_t *vals, int32_t* output,
                                                      size_t output_size, int32_t* count);

template CUDA_LIB_EXPORT void CalSetSizeInts<int8_t>(int64_t * indices_t, size_t vals_num, size_t dims,
                                                     int64_t *kernel_strides, const uint32_t &device_id,
                                                     cudaStream_t cuda_stream, int8_t* vals, int32_t* output,
                                                     size_t output_size, int32_t* count);

template CUDA_LIB_EXPORT void CalSetSizeInts<uint16_t>(int64_t * indices_t, size_t vals_num, size_t dims,
                                                       int64_t *kernel_strides, const uint32_t &device_id,
                                                       cudaStream_t cuda_stream, uint16_t* vals, int32_t* output,
                                                       size_t output_size, int32_t* count);

template CUDA_LIB_EXPORT void CalSetSizeInts<uint8_t>(int64_t *indices_t, size_t vals_num, size_t dims,
                                                      int64_t *kernel_strides, const uint32_t &device_id,
                                                      cudaStream_t cuda_stream, uint8_t *vals, int32_t *output,
                                                      size_t output_size, int32_t* count);
