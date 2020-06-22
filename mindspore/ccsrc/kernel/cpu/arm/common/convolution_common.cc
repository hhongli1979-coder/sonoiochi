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

#include <cstring>
#include "kernel/cpu/arm/common/convolution_common.h"

namespace mindspore::kernel {
ConvParameter::~ConvParameter() { delete quant_arg_; }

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

  conv_param->pad_mode_ = const_cast<char *>(AnfAlgo::GetNodeAttr<std::string>(kernel_node, "pad_mode").c_str());
  std::string pad_same = "pad_same";
  // todo
  if (conv_param->pad_mode_ == pad_same) {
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

void InitQuantParam(ConvParameter *conv_param) {}

void CalculateOutActivationRange(uint8_t &out_min, uint8_t &out_max, ConvParameter *conv_param) {
  // todo activation fusion
  auto minimum = std::numeric_limits<uint8_t>::min();
  auto maximum = std::numeric_limits<uint8_t>::max();

  std::string act = "relu";
  auto act_type = conv_param->act_type_;
  if (act_type->type_ == act.c_str()) {
  }
  conv_param->quant_arg_->out_act_min_ = minimum;
  conv_param->quant_arg_->out_act_max_ = maximum;
}

// void FetchInputs(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &outputs, float *input_addr,
//                 float *weight_addr, float *bias_addr, float *output_addr, ConvParameter *conv_param) {
//  input_addr = reinterpret_cast<float *>(inputs[0]->addr);
//  weight_addr = reinterpret_cast<float *>(inputs[1]->addr);
//  if (inputs.size() == 3) {
//    bias_addr = reinterpret_cast<float *>(inputs[2]->addr);
//  } else if (inputs.size() == 2) {
//    size_t bias_size = conv_param->output_channel_ * sizeof(float);
//    auto zero_bias = static_cast<float *>(malloc(bias_size));
//    memset(zero_bias, 0, bias_size);
//    bias_addr = zero_bias;
//  } else {
//    MS_EXCEPTION(ValueError) << "inputs size should be 2 or 3.";
//  }
//  output_addr = reinterpret_cast<float *>(outputs[0]->addr);
//}
}  // namespace mindspore::kernel
