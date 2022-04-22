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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_RESAMPLE2D_IMPL_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_RESAMPLE2D_IMPL_H_
#include "include/cuda_fp16.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_common.h"

template <typename T>
CUDA_LIB_EXPORT void Resample2d(const T *x1, const T *x2 , T *out_data, int batch_x1, int channel_x1, int height_x1,
                                int width_x1, int batch_x2, int channel_x2, int height_x2, int width_x2 ,
                                int batch_output, int channel_output, int height_output, int width_output,
                                int kernel_size, bool bilinear, cudaStream_t cuda_stream);

template <typename T>
CUDA_LIB_EXPORT void Resample2dGrad(const T *x1, const T *x2 , T *dx1, T *dx2, const T *dout,
                                    int batch_x1 , int channel_x1 , int height_x1 , int width_x1,
                                    int batch_x2 , int channel_x2 , int height_x2 , int width_x2,
                                    int batch_dout , int channel_dout , int height_dout , int width_dout,
                                    int kernel_size, bool bilinear, cudaStream_t cuda_stream);

#endif
