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

#include "src/backend/arm/opclib/quantized_add.h"
#include "src/backend/arm/opclib/quantization/fixed_point.h"
#ifdef ENABLE_NEON
#include <arm_neon.h>
#endif

void AddInt8(uint8_t *input0_data, uint8_t *input1_data, uint8_t *output_data, int64_t real_dst_count,
             AddQuantParameter *para) {
  int i = 0;
#ifdef ENABLE_NEON
  int16x8_t input0_offset_vec = vdupq_n_s16(para->input0_offset_);
  int16x8_t input1_offset_vec = vdupq_n_s16(para->input1_offset_);
  int32x4_t output_offset_vec = vdupq_n_s32(para->output_offset_);
  int32x4_t output_activation_min_vec = vdupq_n_s32(para->output_activation_min_);
  int32x4_t output_activation_max_vec = vdupq_n_s32(para->output_activation_max_);
  int32x4_t left_shift_result0_vec = vdupq_n_s32(para->left_shift_result0_);
  int32x4_t left_shift_result1_vec = vdupq_n_s32(para->left_shift_result1_);
  int32x4_t input0_multiplier_vec = vdupq_n_s32(para->input0_multiplier_);
  int32x4_t input1_multiplier_vec = vdupq_n_s32(para->input1_multiplier_);
  int32x4_t output_multiplier_vec = vdupq_n_s32(para->output_multiplier_);
  int32x4_t left_shift_out_vec = vdupq_n_s32((1 << para->left_shift_out_));
  int32x4_t right_shift0_Vec = vdupq_n_s32(-para->right_shift0_);
  int32x4_t right_shift1_vec = vdupq_n_s32(-para->right_shift1_);

  for (; i <= real_dst_count - 8; i += 8) {
    uint8x8_t input1Uint8 = vld1_u8(input0_data);
    int16x8_t input1S16 = vreinterpretq_s16_u16(vmovl_u8(input1Uint8));
    int16x8_t input1Val = vaddq_s16(input1S16, input0_offset_vec);

    uint8x8_t input2Uint8 = vld1_u8(input1_data);
    int16x8_t input2S16 = vreinterpretq_s16_u16(vmovl_u8(input2Uint8));
    int16x8_t input2Val = vaddq_s16(input2S16, input1_offset_vec);

    int32x4_t input10 = vmovl_s16(vget_low_s16(input1Val));
    int32x4_t input11 = vmovl_s16(vget_high_s16(input1Val));
    int32x4_t input20 = vmovl_s16(vget_low_s16(input2Val));
    int32x4_t input21 = vmovl_s16(vget_high_s16(input2Val));

    int32x4_t shiftedInput1ValVec0 = vmulq_s32(input10, left_shift_result0_vec);
    int32x4_t shiftedInput1ValVec1 = vmulq_s32(input11, left_shift_result0_vec);
    int32x4_t shiftedInput2ValVec0 = vmulq_s32(input20, left_shift_result1_vec);
    int32x4_t shiftedInput2ValVec1 = vmulq_s32(input21, left_shift_result1_vec);

    shiftedInput1ValVec0 = vqrdmulhq_s32(shiftedInput1ValVec0, input0_multiplier_vec);
    const int32x4_t fixup00 = vshrq_n_s32(vandq_s32(shiftedInput1ValVec0, right_shift0_Vec), 31);
    const int32x4_t fixedUpX00 = vqaddq_s32(shiftedInput1ValVec0, fixup00);
    const int32x4_t scaledInput1ValVec0 = vrshlq_s32(fixedUpX00, right_shift0_Vec);

    shiftedInput1ValVec1 = vqrdmulhq_s32(shiftedInput1ValVec1, input0_multiplier_vec);
    const int32x4_t fixup01 = vshrq_n_s32(vandq_s32(shiftedInput1ValVec1, right_shift0_Vec), 31);
    const int32x4_t fixedUpX01 = vqaddq_s32(shiftedInput1ValVec1, fixup01);
    const int32x4_t scaledInput1ValVec1 = vrshlq_s32(fixedUpX01, right_shift0_Vec);

    shiftedInput2ValVec0 = vqrdmulhq_s32(shiftedInput2ValVec0, input1_multiplier_vec);
    const int32x4_t fixup20 = vshrq_n_s32(vandq_s32(shiftedInput2ValVec0, right_shift1_vec), 31);
    const int32x4_t fixedUpX20 = vqaddq_s32(shiftedInput2ValVec0, fixup20);
    const int32x4_t scaledInput2ValVec0 = vrshlq_s32(fixedUpX20, right_shift1_vec);

    shiftedInput2ValVec1 = vqrdmulhq_s32(shiftedInput2ValVec1, input1_multiplier_vec);
    const int32x4_t fixup21 = vshrq_n_s32(vandq_s32(shiftedInput2ValVec1, right_shift1_vec), 31);
    const int32x4_t fixedUpX21 = vqaddq_s32(shiftedInput2ValVec1, fixup21);
    const int32x4_t scaledInput2ValVec1 = vrshlq_s32(fixedUpX21, right_shift1_vec);

    int32x4_t raw_sum0 = vaddq_s32(scaledInput1ValVec0, scaledInput2ValVec0);
    int32x4_t raw_sum1 = vaddq_s32(scaledInput1ValVec1, scaledInput2ValVec1);

    raw_sum0 = RoundingDivideByPOT(vqrdmulhq_s32(vmulq_s32(raw_sum0, left_shift_out_vec), output_multiplier_vec),
                                   para->right_shift_out_);

    raw_sum1 = RoundingDivideByPOT(vqrdmulhq_s32(vmulq_s32(raw_sum1, left_shift_out_vec), output_multiplier_vec),
                                   para->right_shift_out_);

    raw_sum0 = vaddq_s32(raw_sum0, output_offset_vec);
    raw_sum1 = vaddq_s32(raw_sum1, output_offset_vec);
    raw_sum0 = vmaxq_s32(raw_sum0, output_activation_min_vec);
    raw_sum1 = vmaxq_s32(raw_sum1, output_activation_min_vec);
    raw_sum0 = vminq_s32(raw_sum0, output_activation_max_vec);
    raw_sum1 = vminq_s32(raw_sum1, output_activation_max_vec);

    int16x4_t raw_sum_s16_n0 = vqmovn_s32(raw_sum0);
    int16x4_t raw_sum_s16_n1 = vqmovn_s32(raw_sum1);

    int16x8_t res_s16 = vcombine_s16(raw_sum_s16_n0, raw_sum_s16_n1);
    uint8x8_t res_u8_n0 = vqmovun_s16(res_s16);
    vst1_u8(output_data, res_u8_n0);

    input0_data += 8;
    input1_data += 8;
    output_data += 8;
  }
  return;
#endif
  for (; i < real_dst_count; i++) {
    const int32_t input0_val = para->input0_offset_ + input0_data[i];
    const int32_t input1_val = para->input1_offset_ + input1_data[i];
    const int32_t shifted_input0_val = input0_val * para->left_shift_result0_;
    const int32_t shifted_input1_val = input1_val * para->left_shift_result1_;
    const int32_t scaled_input0_val = RoundingDivideByPOT(
      SaturatingRoundingDoublingHighMul(shifted_input0_val, para->input0_multiplier_), para->right_shift0_);
    const int32_t scaled_input1_val = RoundingDivideByPOT(
      SaturatingRoundingDoublingHighMul(shifted_input1_val, para->input1_multiplier_), para->right_shift1_);

    const int32_t raw_sum = scaled_input0_val + scaled_input1_val;
    const int32_t raw_output =
      RoundingDivideByPOT(SaturatingRoundingDoublingHighMul(raw_sum * (1 << (unsigned int)para->left_shift_out_),
                                                            para->output_multiplier_),
                          para->right_shift_out_) +
      para->output_offset_;
    if (raw_output > para->output_activation_max_) {
      output_data[i] = para->output_activation_max_;
    } else if (raw_output < para->output_activation_min_) {
      output_data[i] = para->output_activation_min_;
    } else {
      output_data[i] = (uint8_t)raw_output;
    }
  }
  return;
}
