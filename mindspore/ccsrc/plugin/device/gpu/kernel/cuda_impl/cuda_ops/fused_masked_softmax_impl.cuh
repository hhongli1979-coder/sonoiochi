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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_FUSED_MASKED_SOFTMAX_CUH_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_FUSED_MASKED_SOFTMAX_CUH_
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_common.h"

template <typename input_t, typename mask_t>
CUDA_LIB_EXPORT void masked_softmax_forward(input_t *dst, const input_t *src, const mask_t *mask, int query_seq_len,
                                            int key_seq_len, int batches, int attn_heads, int pad_batches,
                                            cudaStream_t custream);

template <typename input_t>
CUDA_LIB_EXPORT void masked_softmax_backward(input_t *grad_input, input_t *grad, const input_t *output,
                                             int query_seq_len, int key_seq_len, int batches, int attn_heads,
                                             cudaStream_t custream);

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_KERNEL_CUDA_IMPL_CUDA_OPS_FUSED_MASKED_SOFTMAX_CUH_
