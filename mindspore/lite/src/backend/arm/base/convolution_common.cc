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

#include <cstring>
#include "src/backend/arm/base/convolution_common.h"

using mindspore::schema::ActivationType;
using mindspore::schema::PadMode;

namespace mindspore::kernel {
void InitConvParam(const CNodePtr &kernel_node, ConvParameter *conv_param) {
  // assume format NHWC
  MS_EXCEPTION_IF_NULL(kernel_node);
  std::vector<size_t> src_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  conv_param->input_batch_ = src_shape[0];
  conv_param->input_h_ = src_shape[1];
  conv_param->input_w_ = src_shape[2];
  conv_param->input_channel_ = src_shape[3];
  std::vector<size_t> dst_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);
  conv_param->output_batch_ = dst_shape[0];
  conv_param->output_h_ = dst_shape[1];
  conv_param->output_w_ = dst_shape[2];
  conv_param->output_channel_ = dst_shape[3];

  std::vector<size_t> weight_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  conv_param->kernel_h_ = weight_shape[1];
  conv_param->kernel_w_ = weight_shape[2];
  auto stride = AnfAlgo::GetNodeAttr<std::vector<int>>(kernel_node, "stride");
  conv_param->stride_h_ = stride[1];
  conv_param->stride_w_ = stride[2];
  auto dilation = AnfAlgo::GetNodeAttr<std::vector<int>>(kernel_node, "dilation");
  conv_param->dilation_h_ = dilation[1];
  conv_param->dilation_w_ = dilation[2];
  auto pad = AnfAlgo::GetNodeAttr<std::vector<int>>(kernel_node, "pad");
  conv_param->pad_h_ = pad[1];
  conv_param->pad_w_ = pad[2];

  auto anf_pad_mode = const_cast<char *>(AnfAlgo::GetNodeAttr<std::string>(kernel_node, "pad_mode").c_str());
  std::string pad_same = "pad_same";

  // todo
  if (std::string(anf_pad_mode) == pad_same) {
//    conv_param->pad_mode_ = pad_same.c_str();
    conv_param->pad_h_ = ((conv_param->output_h_ - 1) * conv_param->stride_h_ +
                          (conv_param->kernel_h_ - 1) * conv_param->dilation_h_ + 1 - conv_param->input_h_) /
                         2;
    conv_param->pad_w_ = ((conv_param->output_w_ - 1) * conv_param->stride_w_ +
                          (conv_param->kernel_w_ - 1) * conv_param->dilation_w_ + 1 - conv_param->input_w_) /
                         2;
  }
  // todo
  // set quant param if data type is uint8
  InitQuantParam(conv_param);
  uint8_t out_min = 0, out_max = 0;
  CalculateOutActivationRange(out_min, out_max, conv_param);
}

void InitConvParam(ConvParameter *conv_param) {
  // assume format NHWC
  // todo
  // set quant param if data type is uint8
  InitQuantParam(conv_param);
  uint8_t out_min = 0, out_max = 0;
  CalculateOutActivationRange(out_min, out_max, conv_param);
}

void InitQuantParam(ConvParameter *conv_param) {}

void ConvInferShape(ConvParameter *param, int input_h, int input_w, int *output_h, int *output_w) {
  int kernel_w = param->kernel_w_;
  int kernel_h = param->kernel_h_;
  int stride_w = param->stride_w_;
  int stride_h = param->stride_h_;
  int dilate_w = param->dilation_w_;
  int dilate_h = param->dilation_h_;
  int pad_w = param->pad_w_;
  int pad_h = param->pad_h_;

  if (std::string(param->pad_mode_) == "pad_same") {
    *output_w = ceil((float)input_w / (float)stride_w);
    *output_h = ceil((float)(float)input_h / (float)stride_h);
    param->pad_w_ = ((*output_w - 1) * stride_w + (kernel_w - 1) * dilate_w + 1 - input_w) / 2;
    param->pad_h_ = ((*output_h - 1) * stride_h + (kernel_h - 1) * dilate_h + 1 - input_h) / 2;
  } else {
    *output_w = ceil(((float)input_w + pad_w + pad_w - ((float)kernel_w - 1) * (float)dilate_w) / (float)stride_w);
    *output_h = ceil(((float)input_h + pad_h + pad_h - ((float)kernel_h - 1) * (float)dilate_h) / (float)stride_h);
  }
}

void CalculateOutActivationRange(uint8_t &out_min, uint8_t &out_max, ConvParameter *conv_param) {
  // todo activation fusion
  auto minimum = std::numeric_limits<uint8_t>::min();
  auto maximum = std::numeric_limits<uint8_t>::max();

  auto act_type = conv_param->act_type_;
  ActivationType lite_act_type;
  std::string act_type_name = "relu";
  if (act_type == act_type_name) {
  }
  conv_param->quant_arg_.out_act_min_ = minimum;
  conv_param->quant_arg_.out_act_max_ = maximum;
}
}  // namespace mindspore::kernel
