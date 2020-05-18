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

#ifndef MINDSPORE_CCSRC_KERNEL_ARMCPU_CONVOLUTION_BASE_H_
#define MINDSPORE_CCSRC_KERNEL_ARMCPU_CONVOLUTION_BASE_H_

#include <vector>
#include <string>
#include <limits>
#include "ir/anf.h"
#ifdef MS_USE_NEON
#include <arm_neon.h>
#endif

namespace mindspore::kernel {
#define UP_DIV(x, y) (((x) + (y) - (1)) / (y))

struct ConvParameter {
  int kernel_h_;
  int kernel_w_;
  int stride_h_;
  int stride_w_;
  int dilation_h_;
  int dilation_w_;
  int pad_h_;
  int pad_w_;
  std::string pad_mode_;
  int input_batch_;
  int input_h_;
  int input_w_;
  int input_channel_;
  int output_batch_;
  int output_h_;
  int output_w_;
  int output_channel_;
  float fp_out_act_min_;
  float fp_out_act_max_;
  int input_zero_point_;
  double input_scale_;
  int weight_zero_point_;
  double weight_scale_;
  int output_zero_point_;
  double output_scale_;
  int32_t out_act_min_;
  int32_t out_act_max_;
};

struct Im2ColParameter {
  int kernel_h_;
  int kernel_w_;
  int stride_h_;
  int stride_w_;
  int dilation_h_;
  int dilation_w_;
  int pad_h_;
  int pad_w_;
  int input_h_;
  int input_w_;
  int input_channel_;
  int output_h_;
  int output_w_;
  int output_channel_;
};

struct Packed {
  bool packed_{};
  void *data_ = nullptr;
  // data type
};

struct GemmParam {
  Packed *input_;
  Packed *weight_;
  void *output_data_;
};

static inline void InitIm2ColParam(const ConvParameter *conv_param, Im2ColParameter *im2col_param);

static inline void InitConvParam(const CNodePtr &kernel_node, ConvParameter *conv_param);

template <typename T>
static inline void Im2ColPack(T *input_data, Im2ColParameter *im2col_param, Packed *packed_input);

template <typename T>
static inline void PackWeight(T *weight_data, ConvParameter *conv_param, Packed *packed_weight);

static inline void Gemm(const Packed *packed_input, const Packed *packed_weight, float *output_data,
                        ConvParameter *conv_param, const float *bias_data);

static inline void Gemm(const Packed *packed_input, const Packed *packed_weight, uint8_t *output_data,
                        ConvParameter *conv_param, const int32_t *bias_data);

static inline void Gemm(const float *input_data, const float *weight_data, float *output_data,
                        ConvParameter *conv_param, const float *bias_data);

template <typename T>
static inline void CalculateOutActivationRange(T &out_min, T &out_max, ConvParameter *conv_param) {
  auto minimum = std::numeric_limits<T>::min();
  auto maximum = std::numeric_limits<T>::max();
  if (std::is_same<T, float>::value) {
    conv_param->fp_out_act_min_ = minimum;
    conv_param->fp_out_act_max_ = maximum;
  } else if (std::is_same<T, uint8_t>::value) {
    conv_param->out_act_min_ = minimum;
    conv_param->out_act_max_ = maximum;
  } else {
    MS_EXCEPTION(ValueError) << "Unsupported data type.";
  }
}
}  // namespace mindspore::kernel

#endif  // MINDSPORE_CCSRC_KERNEL_ARMCPU_CONVOLUTION_BASE_H_
