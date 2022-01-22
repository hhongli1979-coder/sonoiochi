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

#ifndef MINDSPORE_CCSRC_KERNEL_GPU_CUDA_IMP_AVG_POOL3D_IMPL_H_
#define MINDSPORE_CCSRC_KERNEL_GPU_CUDA_IMP_AVG_POOL3D_IMPL_H_

#include "runtime/device/gpu/cuda_common.h"

struct AVG_POOL3D_PARA{
  size_t in_size_d;
  size_t in_size_h;
  size_t in_size_w;
  size_t out_size_d;
  size_t out_size_h;
  size_t out_size_w;
  size_t kernel_size_d;
  size_t kernel_size_h;
  size_t kernel_size_w;
  size_t stride_size_d;
  size_t stride_size_h;
  size_t stride_size_w;
  size_t padding_d_l;
  size_t padding_h_l;
  size_t padding_w_l;
  size_t padding_d_r;
  size_t padding_h_r;
  size_t padding_w_r;
};

template <typename T>
void ApplyAvgPool3D(const size_t size, size_t channel, T *input_data, T *output_data, AVG_POOL3D_PARA pool_para,
  bool count_include_pad_, int64_t divisor_override_, cudaStream_t cuda_stream);

#endif  // MINDSPORE_CCSRC_KERNEL_GPU_CUDA_IMP_AVG_POOL3D_IMPL_H_
