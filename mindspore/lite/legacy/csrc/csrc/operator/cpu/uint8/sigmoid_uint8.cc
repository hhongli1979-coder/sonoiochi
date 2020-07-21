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

#include "sigmoid_uint8.h"
#include "csrc/operator/cpu/uint8/op_func_comm_uint8.h"
#include "csrc/operator/cpu/common/fixed_point.h"

namespace mindspore {
namespace predict_c {
SigmoidUint8::SigmoidUint8(const Vector<mindspore::predict_c::Tensor *> &inputs,
                           const Vector<mindspore::predict_c::Tensor *> &outputs,
                           const mindspore::predict_c::OpDef &opDef, const mindspore::predict_c::InnerContext *ctx,
                           const mindspore::predict_c::OpDesc &desc)
    : OpActivation(inputs, outputs, opDef, ctx, desc) {}

static void Logistic(const uint8_t *input_data, const Vector<int64_t> &input_dims, int32_t inputZeroPoint,
                     int32_t input_range_radius, int32_t input_multiplier, int input_left_shift, uint8_t *output_data,
                     const Vector<int64_t> &output_dims) {
  int size = 1;
  for (int i = 0; i < input_dims.size(); i++) {
    size *= input_dims.at(i);
  }

  int c = 0;

#ifdef MS_USE_NEON
  // Handle 16 values at a time
  for (; c <= size - 16; c += 16) {
    // Read input uint8 values, cast to int16 and subtract inputZeroPoint
    uint8x16_t input_val_u8 = vld1q_u8(input_data + c);
    int16x8_t input_val_centered_0 =
      vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(input_val_u8))), vdupq_n_s16(inputZeroPoint));
    int16x8_t input_val_centered_1 =
      vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(input_val_u8))), vdupq_n_s16(inputZeroPoint));

    // Prepare the bit masks that we will use at the end to implement the logic
    // that was expressed in the scalar code with branching:
    //   if (input_val_centered < -input_range_radius) {
    //     output_val = 0
    //   } else if (input_val_centered > input_range_radius) {
    //     output_val = 255
    //   } else {
    //     ...
    uint16x8_t mask_rightclamp_0 = vcgtq_s16(input_val_centered_0, vdupq_n_s16(input_range_radius));
    uint16x8_t mask_rightclamp_1 = vcgtq_s16(input_val_centered_1, vdupq_n_s16(input_range_radius));
    uint16x8_t mask_leftclamp_0 = vcgeq_s16(input_val_centered_0, vdupq_n_s16(-input_range_radius));
    uint16x8_t mask_leftclamp_1 = vcgeq_s16(input_val_centered_1, vdupq_n_s16(-input_range_radius));
    uint8x16_t mask_rightclamp = vcombine_u8(vshrn_n_u16(mask_rightclamp_0, 8), vshrn_n_u16(mask_rightclamp_1, 8));
    uint8x16_t mask_leftclamp = vcombine_u8(vshrn_n_u16(mask_leftclamp_0, 8), vshrn_n_u16(mask_leftclamp_1, 8));

    // This performs what is expressed in the scalar code as
    // const int32 input_val_rescaled =
    //     MultiplyByQuantizedMultiplierGreaterThanOne(
    //         input_val_centered, input_multiplier, input_left_shift)
    int32x4_t input_val_rescaled_0 =
      vshlq_s32(vmovl_s16(vget_low_s16(input_val_centered_0)), vdupq_n_s32(input_left_shift));
    int32x4_t input_val_rescaled_1 =
      vshlq_s32(vmovl_s16(vget_high_s16(input_val_centered_0)), vdupq_n_s32(input_left_shift));
    int32x4_t input_val_rescaled_2 =
      vshlq_s32(vmovl_s16(vget_low_s16(input_val_centered_1)), vdupq_n_s32(input_left_shift));
    int32x4_t input_val_rescaled_3 =
      vshlq_s32(vmovl_s16(vget_high_s16(input_val_centered_1)), vdupq_n_s32(input_left_shift));
    input_val_rescaled_0 = vqrdmulhq_n_s32(input_val_rescaled_0, input_multiplier);
    input_val_rescaled_1 = vqrdmulhq_n_s32(input_val_rescaled_1, input_multiplier);
    input_val_rescaled_2 = vqrdmulhq_n_s32(input_val_rescaled_2, input_multiplier);
    input_val_rescaled_3 = vqrdmulhq_n_s32(input_val_rescaled_3, input_multiplier);

    // Invoke gemmlowp::logistic on FixedPoint wrapping int32x4_t
    using FixedPoint4 = FixedPoint<int32x4_t, 4>;
    using FixedPoint0 = FixedPoint<int32x4_t, 0>;
    const FixedPoint4 input_val_f4_0 = FixedPoint4::FromRaw(input_val_rescaled_0);
    const FixedPoint4 input_val_f4_1 = FixedPoint4::FromRaw(input_val_rescaled_1);
    const FixedPoint4 input_val_f4_2 = FixedPoint4::FromRaw(input_val_rescaled_2);
    const FixedPoint4 input_val_f4_3 = FixedPoint4::FromRaw(input_val_rescaled_3);
    const FixedPoint0 output_val_f0_0 = logistic(input_val_f4_0);
    const FixedPoint0 output_val_f0_1 = logistic(input_val_f4_1);
    const FixedPoint0 output_val_f0_2 = logistic(input_val_f4_2);
    const FixedPoint0 output_val_f0_3 = logistic(input_val_f4_3);

    // Divide by 2^23 as in the scalar code
    int32x4_t output_val_s32_0 = RoundingDivideByPOT(output_val_f0_0.raw(), 23);
    int32x4_t output_val_s32_1 = RoundingDivideByPOT(output_val_f0_1.raw(), 23);
    int32x4_t output_val_s32_2 = RoundingDivideByPOT(output_val_f0_2.raw(), 23);
    int32x4_t output_val_s32_3 = RoundingDivideByPOT(output_val_f0_3.raw(), 23);

    // Cast output values to uint8, saturating
    int16x8_t output_val_s16_0 = vcombine_s16(vqmovn_s32(output_val_s32_0), vqmovn_s32(output_val_s32_1));
    int16x8_t output_val_s16_1 = vcombine_s16(vqmovn_s32(output_val_s32_2), vqmovn_s32(output_val_s32_3));
    uint8x16_t output_val_u8 = vcombine_u8(vqmovun_s16(output_val_s16_0), vqmovun_s16(output_val_s16_1));

    // Perform the bit-masking with the bit masks computed at the beginning,
    // see the comment there.
    output_val_u8 = vorrq_u8(output_val_u8, mask_rightclamp);
    output_val_u8 = vandq_u8(output_val_u8, mask_leftclamp);

    // Store back to memory
    vst1q_u8(output_data + c, output_val_u8);
  }
#endif
  // Leftover loop: handle one value at a time with scalar code.
  for (; c < size; ++c) {
    const uint8_t input_val_u8 = input_data[c];
    const int32_t input_val_centered = static_cast<int32_t>(input_val_u8) - inputZeroPoint;
    uint8_t output_val;
    if (input_val_centered < -input_range_radius) {
      output_val = 0;
    } else if (input_val_centered > input_range_radius) {
      output_val = 255;
    } else {
      const int32_t input_val_rescaled =
        MultiplyByQuantizedMultiplierGreaterThanOne(input_val_centered, input_multiplier, input_left_shift);
      const FixedPoint<int32_t, 4> input_val_f4 = FixedPoint<int32_t, 4>::FromRaw(input_val_rescaled);
      const FixedPoint<int32_t, 0> output_val_f0 = logistic(input_val_f4);
      int32_t output_val_s32 = RoundingDivideByPOT(output_val_f0.raw(), 23);
      if (output_val_s32 == 256) {
        output_val_s32 = 255;
      }
      MS_ASSERT(output_val_s32 >= 0);
      MS_ASSERT(output_val_s32 <= 255);
      output_val = static_cast<uint8_t>(output_val_s32);
    }
    output_data[c] = output_val;
  }
}

int SigmoidUint8::Init(const Vector<mindspore::predict_c::Tensor *> &inputs,
                       const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto quantArgs = GetQuantParams(inputs, outputs);
  MS_ASSERT(inputs.size() == 1);
  MS_ASSERT(outputs.size() == 1);
  MS_ASSERT(quantArgs.size() == 2);
  MS_ASSERT(quantArgs.at(0) != nullptr);
  auto inputScale = quantArgs.at(0)->scale;
  inputZeroPoint = quantArgs.at(0)->zeroPoint;
  MS_ASSERT(quantArgs.at(1) != nullptr);
  auto outputScale = quantArgs.at(1)->scale;
  auto outputZeroPoint = quantArgs.at(1)->zeroPoint;

  MS_ASSERT(1 == inputs.size() && 1 == outputs.size());
  MS_ASSERT(outputZeroPoint == 0 && abs(outputScale - 1.0f / 256) < 0.00001);

  static constexpr int kInputIntegerBits = 4;
  const double inputRealMultiplier = inputScale * static_cast<double>(1 << (31 - kInputIntegerBits));
  QuantizeMultiplierGreaterThanOne(inputRealMultiplier, &inputMultiplier, &inputLeftShift);
  inputRangeRadius = CalculateInputRadius(kInputIntegerBits, inputLeftShift);

  return RET_OK;
}

int SigmoidUint8::Execute(const Vector<mindspore::predict_c::Tensor *> &inputs,
                          const Vector<mindspore::predict_c::Tensor *> &outputs) {
  auto input = inputs[0], output = outputs[0];
  auto inputDims = input->GetDims();
  auto outputDims = output->GetDims();

  mindspore::predict_c::Logistic((uint8_t *)input->GetData(), inputDims, inputZeroPoint, inputRangeRadius,
                               inputMultiplier, inputLeftShift, (uint8_t *)output->GetData(), outputDims);

  return RET_OK;
}
}  // namespace predict_c
}  // namespace mindspore