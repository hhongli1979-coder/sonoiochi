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
#include "nnacl/int8/relux_int8.h"

void ReluXInt8(const int8_t *src, int length, int8_t *dst, const ReluXQuantArg *arg) {
  int i = 0;

#ifdef ENABLE_NEON
  const int l8 = length & (~7);
  const int32x4_t input_zp = vdupq_n_s32(arg->input_arg.zp_);
  const int32x4_t input_mp = vdupq_n_s32(arg->input_multiplier_);
  const int32x4_t left_shift = vdupq_n_s32(1U << arg->left_shift_);
  const int right_shift = -arg->right_shift_;

  const int32x4_t output_zp = vdupq_n_s32(arg->output_arg.zp_);
  const int32x4_t output_max = vdupq_n_s32(arg->quantized_output_max);

  for (; i < l8; i += C8NUM) {
    const int16x8_t x = vmovl_s8(vld1_s8(src + i));

    const int32x4_t x0 = vmaxq_s32(vmovl_s16(vget_low_s16(x)), input_zp);
    const int32x4_t x1 = vmaxq_s32(vmovl_s16(vget_high_s16(x)), input_zp);

    const int32x4_t input_val_0 = vsubq_s32(x0, input_zp);
    const int32x4_t input_val_1 = vsubq_s32(x1, input_zp);

    const int32x4_t scaled_input_0 = SaturatingRoundingDoublingHighMulInt32x4(input_val_0, input_mp);
    const int32x4_t scaled_input_1 = SaturatingRoundingDoublingHighMulInt32x4(input_val_1, input_mp);

    const int32x4_t shifted_input_0 = RoundingDivideByPOTInt32x4(vmulq_s32(scaled_input_0, left_shift), right_shift);
    const int32x4_t shifted_input_1 = RoundingDivideByPOTInt32x4(vmulq_s32(scaled_input_1, left_shift), right_shift);

    const int32x4_t output_0 = vminq_s32(vaddq_s32(shifted_input_0, output_zp), output_max);
    const int32x4_t output_1 = vminq_s32(vaddq_s32(shifted_input_1, output_zp), output_max);

    const int16x4_t out0 = vmovn_s32(output_0);
    const int16x4_t out1 = vmovn_s32(output_1);
    const int8x8_t out01 = vmovn_s16(vcombine_s16(out0, out1));

    vst1_s8(dst + i, out01);
  }
#endif

  for (; i < length; ++i) {
    if (src[i] <= arg->input_arg.zp_) {
      dst[i] = arg->output_arg.zp_;
      continue;
    }
    const int32_t input_val = src[i] - arg->input_arg.zp_;
    const int32_t scaled_input = SaturatingRoundingDoublingHighMul(input_val, arg->input_multiplier_);
    const int32_t shifted_input = RoundingDivideByPOT(scaled_input * (1U << arg->left_shift_), -arg->right_shift_);
    const int32_t output = shifted_input + arg->output_arg.zp_;
    dst[i] = (int8_t)MSMIN(output, arg->quantized_output_max);
  }
}
