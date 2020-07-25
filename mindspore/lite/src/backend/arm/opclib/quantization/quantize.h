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

#ifndef MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_QUANTIZATION_QUANTIZE_H_
#define MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_QUANTIZATION_QUANTIZE_H_

#include <stdint.h>
#include <math.h>
#include <stdlib.h>

struct QuantArg {
  double scale_;
  int32_t zp_;
};

struct ConvQuantArg {
  QuantArg **quant_args_;
  double *real_multiplier_;
  int32_t *left_shift_;
  int32_t *right_shift_;
  int32_t *quant_multiplier_;
  int32_t *out_act_min_;
  int32_t *out_act_max_;
};

struct ConcatQuantArg {
  int *input_sizes_;
  int output_size_;
  int **input_shapes_;
  int *output_shape_;
  size_t input_num_;
  size_t output_dim_;
  QuantArg *in_quant_args_;
  QuantArg out_quant_args_;
};

inline void QuantizeMultiplier(double double_multiplier, int32_t *quantized_multiplier, int *shift) {
  if (quantized_multiplier == nullptr || shift == nullptr) {
    return;
  }
  if (double_multiplier == 0.) {
    *quantized_multiplier = 0;
    *shift = 0;
    return;
  }
  const double q = frexp(double_multiplier, shift);
  auto q_fixed = static_cast<int64_t>(round(q * (1ll << 31)));
  if (q_fixed == (1ll << 31)) {
    q_fixed /= 2;
    ++*shift;
  }
  *quantized_multiplier = static_cast<int32_t>(q_fixed);
}

inline void QuantizeMultiplierSmallerThanOne(double double_multiplier, int32_t *quantized_multiplier,
                                             int *right_shift) {
  if (quantized_multiplier == nullptr || right_shift == nullptr) {
    return;
  }
  int shift;
  QuantizeMultiplier(double_multiplier, quantized_multiplier, &shift);
  *right_shift = -shift;
}

inline void QuantizeToUint8(float real_value, uint8_t &quantized_value, float scale, int32_t zp) {
  quantized_value = round(real_value / scale + zp);
}

inline void QuantizeToInt8(float real_value, int8_t &quantized_value, float scale, int32_t zp) {
  quantized_value = round(real_value / scale + zp);
}

#endif  // MINDSPORE_LITE_SRC_BACKEND_ARM_OPCLIB_QUANTIZATION_QUANTIZE_H_
