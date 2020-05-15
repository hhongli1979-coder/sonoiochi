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
#include "ir/anf.h"

namespace mindspore {
namespace kernel {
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
  bool packed = false;
  void *data;
  // data type
  int stride;
};

struct GemmParam {
  Packed *input;
  Packed *weight;
  void *output_data;
};

static inline void InitIm2ColParam(const ConvParameter *conv_param, Im2ColParameter *im2col_param);
static inline void InitConvParam(const CNodePtr &kernel_node, ConvParameter *conv_param);
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_KERNEL_ARMCPU_CONVOLUTION_BASE_H_
