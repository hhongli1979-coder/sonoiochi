/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include <stdint.h>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/extract_image_patches_impl.cuh"
#include "include/cuda_fp16.h"
#include "include/cuda_runtime.h"

template <typename T>
__global__ void ExtractImagePatches(const T *input, const int64_t kernel_d, const int64_t kernel_h, const int64_t kernel_w, 
                                                    const int64_t strides_d, const int64_t strides_h, const int64_t strides_w, 
                                                    const Eigen::PaddingType& padding_, const size_t num_count, T *output,
                                                    const uint32_t &device_id, cudaStream_t cuda_stream) {
  for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < num_count; pos += blockDim.x * gridDim.x) {
    const int64_t batch = input[pos].dim_size(0);
    const int64_t in_d = input[pos].dim_size(1);
    const int64_t in_h = input[pos].dim_size(2);
    const int64_t in_w = input[pos].dim_size(3);
    const int64_t depth = input[pos].dim_size(4);
    int64_t out_planes = 0, out_rows = 0, out_cols = 0;

    if (padding_ == "VALID"){
      out_planes = 1+(in_d-kernel_d)/strides_d;
      out_rows = 1+(in_h-kernel_h)/strides_h;
      output_cols = 1+(in_w-kernel_w)/strides_w;
    }else if (padding_ == "SAME"){
      out_planes = (in_d+strides_d-1)/strides_d;
      out_rows = (in_h+strides_h-1)/strides_h;
      out_cols = (in_w+strides_w-1)/strides_w;
    }

    const std::vector<T> out_shape = {
    batch, out_planes, out_rows, out_cols,
    kernel_d * kernel_h * kernel_w * depth};

    // If there is nothing to compute, return.
    if (out_shape.num_elements() == 0) {
      return;
    }

    output[pos] = out_shape;
  }
  return;
}

template <typename T>
void CalExtractVolumePatches(const T *input, const int64_t kernel_d, const int64_t kernel_h, const int64_t kernel_w, 
                                             const int64_t strides_d, const int64_t strides_h, const int64_t strides_w, 
                                             const Eigen::PaddingType& padding_, const size_t num_count, T *output,
                                             const uint32_t &device_id, cudaStream_t cuda_stream); {
  ExtractVolumePatches<<<CUDA_BLOCKS(device_id, num_count), CUDA_THREADS(device_id), 0, cuda_stream>>>(
    input, kernel_d, kernel_h, kernel_w, strides_d, strides_h, strides_w, padding_, num_count, output);
}

template CUDA_LIB_EXPORT void CalExtractVolumePatches<double>(const double *input, const int64_t kernel_d, const int64_t kernel_h, const int64_t kernel_w, 
                                                                                   const int64_t strides_d, const int64_t strides_h, const int64_t strides_w, 
                                                                                   const Eigen::PaddingType& padding_, const size_t num_count, double *output,
                                                                                   const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalExtractVolumePatches<float>(const float *input, const int64_t kernel_d, const int64_t kernel_h, const int64_t kernel_w, 
                                                                                 const int64_t strides_d, const int64_t strides_h, const int64_t strides_w, 
                                                                                 const Eigen::PaddingType& padding_, const size_t num_count, float *output,
                                                                                 const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalExtractVolumePatches<half>(const half *input, const int64_t kernel_d, const int64_t kernel_h, const int64_t kernel_w, 
                                                                               const int64_t strides_d, const int64_t strides_h, const int64_t strides_w, 
                                                                               const Eigen::PaddingType& padding_, const size_t num_count, half *output,
                                                                               const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalExtractVolumePatches<int64_t>(const int64_t *input, const int64_t kernel_d, const int64_t kernel_h, const int64_t kernel_w, 
                                                                                     const int64_t strides_d, const int64_t strides_h, const int64_t strides_w, 
                                                                                     const Eigen::PaddingType& padding_, const size_t num_count, int64_t *output,
                                                                                     const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalExtractVolumePatches<int32_t>(const int32_t *input, const int64_t kernel_d, const int64_t kernel_h, const int64_t kernel_w, 
                                                                                     const int64_t strides_d, const int64_t strides_h, const int64_t strides_w, 
                                                                                     const Eigen::PaddingType& padding_, const size_t num_count, int32_t *output,
                                                                                     const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalExtractVolumePatches<int16_t>(const int16_t *input, const int64_t kernel_d, const int64_t kernel_h, const int64_t kernel_w, 
                                                                                     const int64_t strides_d, const int64_t strides_h, const int64_t strides_w, 
                                                                                     const Eigen::PaddingType& padding_, const size_t num_count, int16_t *output,
                                                                                     const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalExtractVolumePatches<int8_t>(const int8_t *input, const int64_t kernel_d, const int64_t kernel_h, const int64_t kernel_w, 
                                                                                   const int64_t strides_d, const int64_t strides_h, const int64_t strides_w, 
                                                                                   const Eigen::PaddingType& padding_, const size_t num_count, int8_t *output,
                                                                                   const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalExtractVolumePatches<uint64_t>(const uint64_t *input, const int64_t kernel_d, const int64_t kernel_h, const int64_t kernel_w, 
                                                                                       const int64_t strides_d, const int64_t strides_h, const int64_t strides_w, 
                                                                                       const Eigen::PaddingType& padding_, const size_t num_count, uint64_t *output,
                                                                                       const uint32_t &device_id, cudaStream_t cuda_stream);  
template CUDA_LIB_EXPORT void CalExtractVolumePatches<uint32_t>(const uint32_t *input, const int64_t kernel_d, const int64_t kernel_h, const int64_t kernel_w, 
                                                                                       const int64_t strides_d, const int64_t strides_h, const int64_t strides_w, 
                                                                                       const Eigen::PaddingType& padding_, const size_t num_count, uint32_t *output,
                                                                                       const uint32_t &device_id, cudaStream_t cuda_stream);
template CUDA_LIB_EXPORT void CalExtractVolumePatches<uint16_t>(const uint16_t *input, const int64_t kernel_d, const int64_t kernel_h, const int64_t kernel_w, 
                                                                                       const int64_t strides_d, const int64_t strides_h, const int64_t strides_w, 
                                                                                       const Eigen::PaddingType& padding_, const size_t num_count, uint16_t *output,
                                                                                       const uint32_t &device_id, cudaStream_t cuda_stream);                                                                           
template CUDA_LIB_EXPORT void CalExtractVolumePatches<uint8_t>(const uint8_t *input, const int64_t kernel_d, const int64_t kernel_h, const int64_t kernel_w, 
                                                                                     const int64_t strides_d, const int64_t strides_h, const int64_t strides_w, 
                                                                                     const Eigen::PaddingType& padding_, const size_t num_count, uint8_t *output,
                                                                                     const uint32_t &device_id, cudaStream_t cuda_stream);