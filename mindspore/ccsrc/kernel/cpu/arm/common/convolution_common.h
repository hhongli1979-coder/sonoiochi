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
#include "ir/anf.h"
#include "session/anf_runtime_algorithm.h"
#include "kernel/cpu/arm/quantization/quantize.h"

namespace mindspore::kernel {
#define UP_DIV(x, y) (((x) + (y) - (1)) / (y))
#define BLOCK 4
#define TILE_NUM 8

#ifdef BUILD_TEST
#ifdef ENABLE_ARM
#define MS_EXCEPTION(LEVEL) \
  __android_log_print(ANDROID_LOG_ERROR, "OPTEST", "|%d|%s[%d]|: Error!", getpid(), __func__, __LINE__)
#else
#define MS_EXCEPTION(LEVEL) printf("ERROR OPTEST |%d|%s[%d]|: Error!", getpid(), __func__, __LINE__)
#endif
#endif

struct ActivationType {
  char *type_{};
};

struct ConvParameter : public kernel::cpu::arm::OpParameter {
  int kernel_h_{};
  int kernel_w_{};
  int stride_h_{};
  int stride_w_{};
  int dilation_h_{};
  int dilation_w_{};
  int pad_h_{};
  int pad_w_{};
  int n_dim_{};
  char *pad_mode_{};
  int input_batch_{};
  int input_h_{};
  int input_w_{};
  int input_channel_{};
  int output_batch_{};
  int output_h_{};
  int output_w_{};
  int output_channel_{};
  float fp_out_act_min_{};
  float fp_out_act_max_{};
  QuantArg *quant_arg_{};
  ActivationType *act_type_{};
  ~ConvParameter();
};

void InitConvParam(const CNodePtr &kernel_node, ConvParameter *conv_param);

inline void CalculateOutActivationRange(float &out_min, float &out_max, ConvParameter *conv_param) {
  std::vector<std::string> act = {"relu", "relu6", "none"};
  auto minimum = std::numeric_limits<float>::min();
  auto maximum = std::numeric_limits<float>::max();
  auto act_type = conv_param->act_type_;
  if (act_type->type_ == act[0].c_str()) {
    minimum = minimum > 0 ? minimum : 0;
  } else if (act_type->type_ == act[1].c_str()) {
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

void FetchInputs(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs, float *input_addr,
                 float *weight_addr, float *bias_addr, float *output_addr, ConvParameter *conv_param);
}  // namespace mindspore::kernel

#endif  // MINDSPORE_CCSRC_KERNEL_CPU_ARM_COMMON_CONVOLUTION_COMMON_H_
