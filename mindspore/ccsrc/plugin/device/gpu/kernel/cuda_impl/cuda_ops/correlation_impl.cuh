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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_CORRELATION_IMPL_CUH_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_CORRELATION_IMPL_CUH_
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_common.h"

template <typename T>
CUDA_LIB_EXPORT void correlation(T *output, int ob, int oc, int oh, int ow, int ic, int ih, int iw,
                                 T *x1, T *x2, int kernel_size, int max_displacement,
                                 int stride1, int stride2, cudaStream_t stream);

template <typename T>
CUDA_LIB_EXPORT void correlationGradInput1(T *gradOutput, int batchSize, int outputChannels, int outputHeight,
                                           int outputWidth, T *gradInput1, T *padded_input2, int inputChannels,
                                           int p_inputHeight, int p_inputWidth, int pad_size, int kernel_size,
                                           int max_displacement, int stride1, int stride2, cudaStream_t stream);

template <typename T>
CUDA_LIB_EXPORT void correlationGradInput2(T *gradOutput, int batchSize, int outputChannels, int outputHeight,
                                           int outputWidth, T *gradInput2, T *padded_input1, int inputChannels,
                                           int p_inputHeight, int p_inputWidth, int pad_size, int kernel_size,
                                           int max_displacement, int stride1, int stride2, cudaStream_t stream);

template <typename T>
CUDA_LIB_EXPORT void NCHW2NHWCAndpad(T * input, T* output, int batchSize, int channels, int height, int width,
                                     int pad_size, cudaStream_t stream);

#endif
