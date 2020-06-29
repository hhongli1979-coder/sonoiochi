/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_KERNEL_CPU_ARM_OPCLIB_OPCLIB_H
#define MINDSPORE_CCSRC_KERNEL_CPU_ARM_OPCLIB_OPCLIB_H

#ifdef MS_USE_NEON
#include <arm_neon.h>
#endif
#include "kernel/cpu/arm/common/pack.h"
#include "kernel/cpu/arm/common/op_attribute.h"

namespace mindspore::kernel {
#define tile_num 8

// fp32 convolution common (im2col+gemm)
void Conv(float *input_data, Packed *packed_weight, const float *bias_data, float *output_data,
          ConvParameter *conv_param);

// fp32 convolution winograd
void ConvWinogard(float *input_data, float *weight_data, const float *bias_data, float *output_data,
                  ConvParameter *conv_param, int output_unit);

// fp32 conv3x3
void Conv3x3(float *input_data, float *transed_weight, const float *bias_data, float *output_data,
             ConvParameter *conv_param);

#ifdef ENABLE_FP16
// fp16 convolution common (im2col+gemm)
void Conv(float16_t *input_data, Packed *packed_weight, const float16_t *bias_data, float16_t *output_data,
          ConvParameter *conv_param);

// fp16 conv3x3
void Conv3x3(float16_t *input_data, float16_t *transed_weight, const float16_t *bias_data, float16_t *output_data,
             ConvParameter *conv_param);
#endif

// uint8 convolution common
void Conv(uint8_t *input_data, Packed *packed_weight, const int32_t *bias_data, uint8_t *output_data,
          ConvParameter *conv_param);

// uint8 convolution 3x3
void Conv3x3(uint8_t *input_data, int16_t *transed_weight, const int32_t *bias_data, uint8_t *output_data,
             ConvParameter *conv_param);

void DwConv(const float *input_data, const float *weight_data, const float *bias_data, float *output_data,
            ConvParameter *conv_param);

void Concat(float **inputs, float *output_ptr, int input_num, int **input_shapes, int axis, const int *out_shape);

void Concat(uint8_t **inputs, uint8_t *output_ptr, QuantConcatParam *quant_concat_parm);

void AvgPooling(const float *input_ptr, float *output_ptr, PoolingParameter *pooling_param);

void MaxPooling(const float *input_ptr, float *output_ptr, PoolingParameter *pooling_param);

void Reshape(float *input_ptr, float *output_ptr, size_t data_size);

void Reshape(uint8_t *input_ptr, uint8_t *output_ptr, size_t data_size);

void Softmax(float *input_ptr, float *output_ptr, SoftmaxParameter *parameter);

void FusedBatchNorm(const float *input_ptr, const float *scale_ptr, const float *offest_ptr, const float *mean_ptr,
                    const float *variance_ptr, int *input_shapes, float epsilon, float *output_ptr);
}  // namespace mindspore::kernel

#endif  // MINDSPORE_CCSRC_KERNEL_CPU_ARM_OPCLIB_OPCLIB_H
