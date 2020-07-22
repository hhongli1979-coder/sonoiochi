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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_CONV_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_CONV_H_

#ifdef ENABLE_NEON
#include <arm_neon.h>
#endif
#include "src/backend/arm/opclib/pack.h"
#include "src/backend/arm/opclib/op_base.h"
#include "src/backend/arm/opclib/common_func.h"
#include "src/backend/arm/opclib/conv_parameter.h"
#include "src/backend/arm/opclib/strassen_matmul.h"
#include "src/backend/arm/opclib/winograd_utils.h"

using TmpBufferAddress = float *;

#ifndef ENABLE_ARM
void IndirectGemmInt8_24x4_dp(uint8_t *dst, const int8_t *src, const int8_t *weight, const int32_t *bias, size_t ksize,
                              size_t ic4, size_t output_channel, size_t offset, const int32_t *input_sum,
                              size_t act_min, size_t act_max, size_t out_zp, size_t out_multiplier, size_t shift_before,
                              size_t shift_after);

#ifdef ENABLE_FP16
void IndirectGemmFp16_16x8(float16_t *output, float16_t *input, float16_t *weight, float16_t *bias, size_t step,
                           size_t ic4, size_t oc8, size_t offset, size_t mode, size_t writeC4, size_t relu,
                           size_t relu6);
#endif
#endif

// fp32 convolution common (im2col+gemm)
void ConvFp32(float *input_data, float *packed_input, float *packed_weight, const float *bias_data,
              float *tmp_out_block, float *output_data, int task_id, ConvParameter *conv_param);

// fp32 conv1x1 strassen matmul
int Conv1x1Fp32(const float *input_data, const float *weight_data, float *output_data, float *tmp_ptr,
                StrassenMatMulParameter matmul_param);

// fp32 convolution winograd
// todo
// void ConvWinogardFp32(float *trans_input, float *input_data, float *trans_weight, const float *bias_data,
//                      float *gemm_out, float *output_data, float *tmp_out_data, float *tmp_data,
//                      float *insufficient_tmp_data, ConvParameter *conv_param,
//                      InputTransFucParam *input_trans_func_param, OutputTransFucParam *out_trans_func_param,
//                      InputTransformUnitFunc input_trans_func, OutputTransformUnitFunc output_trans_func);
void ConvWinogardFp32(float *input_data, float *trans_weight, const float *bias_data, float *output_data,
                      TmpBufferAddress *buffer_list, int task_id, ConvParameter *conv_param,
                      InputTransformUnitFunc input_trans_func, OutputTransformUnitFunc output_trans_func);

// fp32 conv3x3
void Conv3x3Fp32(float *input_data, float *transed_weight, const float *bias_data, float *output_data,
                 float *tile_buffer, float *block_unit_buffer, float *tmp_dst_buffer, int task_id,
                 ConvParameter *conv_param);

#ifdef ENABLE_FP16
// fp16 convolution common (im2col+gemm)
void ConvFp16(float16_t *input_data, float16_t *packed_input, float16_t *packed_weight, float16_t *bias_data,
              float16_t *tmp_out_block, float16_t *output_data, int task_id, ConvParameter *conv_param);

// fp16 conv3x3
void Conv3x3Fp16(float16_t *input_data, float16_t *transed_weight, const float16_t *bias_data, float16_t *output_data,
                 float16_t *tile_buffer, float16_t *block_unit_buffer, float16_t *tmp_dst_buffer, float16_t *tmp_out,
                 int task_id, ConvParameter *conv_param);
#endif

// int8 convolution common
void ConvInt8(uint8_t *input_data, int8_t *packed_input, int8_t *packed_weight, const int32_t *bias_data,
              int32_t *tmp_dst, uint8_t *tmp_out, uint8_t *output_data, int32_t *input_sum, int task_id,
              ConvParameter *conv_param);

// int8 convolution 3x3
void Conv3x3Int8(int16_t *input_data, int16_t *transed_weight, const int32_t *bias_data, uint8_t *output_data,
                 int16_t *tile_buffer, int16_t *block_unit_buffer, int32_t *tmp_dst_buffer, uint8_t *tmp_out,
                 int task_id, ConvParameter *conv_param);

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_CONV_H_
