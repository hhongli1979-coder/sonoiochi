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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_SAMPLE_DISTORTED_BOUNDING_BOX_V2_IMPL_CUH_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_SAMPLE_DISTORTED_BOUNDING_BOX_V2_IMPL_CUH_

#include <curand_kernel.h>
#include <random>
#include <cuda_runtime.h>
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_device_info.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_common.h"


template <typename T>
void SampleDistortedBoundingBoxV2(T *image_size, int seed, int seed2, float ms_min_sample_aspect_ratio,
            float ms_max_sample_aspect_ratio, float min_area_range, float max_area_range, int max_attempts, 
            bool use_image_if_no_bounding_boxes, int *output, curandState *globalState, cudaStream_t cuda_stream);
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_SAMPLE_DISTORTED_BOUNDING_BOX_V2_IMPL_CUH_
