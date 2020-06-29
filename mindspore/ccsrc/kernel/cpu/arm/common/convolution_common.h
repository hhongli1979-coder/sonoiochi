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

#ifndef MINDSPORE_CCSRC_KERNEL_CPU_ARM_COMMON_CONVOLUTION_COMMON_H_
#define MINDSPORE_CCSRC_KERNEL_CPU_ARM_COMMON_CONVOLUTION_COMMON_H_

#include <vector>
#include <string>
#include <limits>
#include <unistd.h>
#ifdef ENABLE_ARM
#include <arm_neon.h>
#include <android/log.h>
#endif
#include "kernel/cpu/arm/lite_kernel.h"
#include "ir/anf.h"
#include "session/anf_runtime_algorithm.h"
#include "mindspore/ccsrc/kernel/cpu/arm/opclib/op_attribute.h"

namespace mindspore::kernel {
#define UP_DIV(x, y) (((x) + (y) - (1)) / (y))
#define BLOCK 4

using mindspore::lite::FmkType;
using mindspore::lite::PadMode;
using mindspore::lite::QuantType;

void InitConvParam(const CNodePtr &kernel_node, ConvParameter *conv_param);

void InitConvParam(ConvParameter *conv_param);

inline void CalculateOutActivationRange(float &out_min, float &out_max, ConvParameter *conv_param) {
  auto minimum = std::numeric_limits<float>::min();
  auto maximum = std::numeric_limits<float>::max();
  auto act_type = conv_param->act_type_;
  if (act_type == "relu") {
    minimum = minimum > 0 ? minimum : 0;
  } else if (act_type == "relu6") {
    minimum = minimum > 0 ? minimum : 0;
    maximum = maximum < 6 ? maximum : 6;
  } else {
  }
  conv_param->fp_out_act_min_ = minimum;
  conv_param->fp_out_act_max_ = maximum;
}

void CalculateOutActivationRange(uint8_t &out_min, uint8_t &out_max, ConvParameter *conv_param);

inline void ConvPostFunc(float *src_data, const float *bias_data, int out_channel, float fp_out_act_min,
                         float fp_out_act_max) {
  for (int i = 0; i < out_channel; i++) {
    src_data[i] += bias_data[i];
    src_data[i] = src_data[i] > fp_out_act_min ? src_data[i] : fp_out_act_min;
    src_data[i] = src_data[i] < fp_out_act_max ? src_data[i] : fp_out_act_max;
  }
}

void InitQuantParam(ConvParameter *conv_param);

void ConvInferShape(ConvParameter *param, int input_h, int input_w, int *output_h, int *output_w);
}  // namespace mindspore::kernel

#endif  // MINDSPORE_CCSRC_KERNEL_CPU_ARM_COMMON_CONVOLUTION_COMMON_H_
