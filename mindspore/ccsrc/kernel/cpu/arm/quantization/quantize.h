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

#ifndef MINDSPORE_CCSRC_KERNEL_CPU_ARM_QUANTIZATION_QUANTIZE_H_
#define MINDSPORE_CCSRC_KERNEL_CPU_ARM_QUANTIZATION_QUANTIZE_H_

#include <cstdint>
#include <cmath>
#include "kernel/cpu/arm/lite_kernel.h"

namespace mindspore::kernel {
struct QuantArg {
  int *input_zero_point_{};  // store per layer or per channel value
  double *input_scale_{};
  int *weight_zero_point_{};
  double *weight_scale_{};
  int *output_zero_point_{};
  double *output_scale_{};
  double *real_multiplier_{};
  int32_t out_act_min_{};
  int32_t out_act_max_{};
  bool per_layer_{};
  int left_shift_{};
  int right_shift_{};
  int quant_multiplier_{};
  ~QuantArg();
};

struct QuantConcatParam {
  int *input_sizes_{};
  int **input_shapes_{};
  int *output_shape_{};
  int axis_;
  size_t input_num_;
  float *inputs_scale_{};
  int *inputs_zp_{};
  float output_scale_;
  int output_zp_;
  ~QuantConcatParam();
};

inline void QuantizeMultiplier(double double_multiplier, int32_t *quantized_multiplier,
                               int *shift) {
  if (quantized_multiplier == nullptr || shift == nullptr) {
    return;
  }
  if (double_multiplier == 0.) {
    *quantized_multiplier = 0;
    * shift =0;
    return;
  }
  const double q = std::frexp(double_multiplier, shift);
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
}  // namespace mindspore::kernel
#endif  // MINDSPORE_CCSRC_KERNEL_CPU_ARM_QUANTIZATION_QUANTIZE_H_
