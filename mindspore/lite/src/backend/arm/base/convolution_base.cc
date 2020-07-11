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

#include "src/backend/arm/base/convolution_base.h"
#include "schema/model_generated.h"
#include "src/kernel_factory.h"

using mindspore::schema::ActivationType;
using mindspore::schema::PadMode;
using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_Conv2D;

namespace mindspore::kernel {
int ConvolutionBaseCPUKernel::Init() {
  auto conv_param = (ConvParameter *)opParameter;
  conv_param->input_batch_ = this->inputs_.front()->shape().at(kNHWC_N);
  conv_param->input_h_ = this->inputs_.front()->shape().at(kNHWC_H);
  conv_param->input_w_ = this->inputs_.front()->shape().at(kNHWC_W);
  conv_param->input_channel_ = this->inputs_.front()->shape().at(kNHWC_C);
  conv_param->output_batch_ = this->outputs_.front()->shape().at(kNHWC_N);
  conv_param->output_h_ = this->outputs_.front()->shape().at(kNHWC_H);
  conv_param->output_channel_ = this->inputs_.front()->shape().at(kNHWC_W);
  conv_param->output_channel_ = this->inputs_.front()->shape().at(kNHWC_C);

  return 0;
}

int ConvolutionBaseCPUKernel::InferShape() {
  if (kInputSize1 != this->inputs_.size() && kInputSize2 != this->inputs_.size()) {
    MS_LOG(ERROR) << "Add should has two or three inputs";
    return -1;
  }
  if (1 != this->outputs_.size()) {
    MS_LOG(ERROR) << "Add should has one outputs";
    return -1;
  }
  auto *input_tensor = inputs_.front();
  auto *weight_tensor = inputs_.at(kWeightIndex);
  auto *out_tensor = outputs_.front();
  MS_ASSERT(input_tensor != nullptr);
  MS_ASSERT(out_tensor != nullptr);

  auto in_shape = input_tensor->shape();
  int input_h = in_shape.at(kNHWC_H);
  int input_w = in_shape.at(kNHWC_W);
  int output_w = 0, output_h = 0;

  ConvInferShape((ConvParameter *)opParameter, input_h, input_w, &output_h, &output_w);

  std::vector<int> out_shape{input_tensor->shape()};
  out_shape.at(kNHWC_H) = output_h;
  out_shape.at(kNHWC_W) = output_w;
  out_shape.at(kNHWC_C) = weight_tensor->shape()[kNHWC_N];
  out_tensor->set_shape(out_shape);
  out_tensor->set_data_type(input_tensor->data_type());
  auto conv_param = (ConvParameter *)opParameter;
  conv_param->output_h_ = output_h;
  conv_param->output_w_ = output_w;
  return 0;
}

void InitConvParam(ConvParameter *conv_param) {
  // assume format NHWC
  // todo
  // set quant param if data type is int8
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

  if (param->pad_mode_ == PADMODE_SAME) {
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
  if (act_type == ACTIVATION_RELU) {
  }
  conv_param->quant_arg_.out_act_min_ = minimum;
  conv_param->quant_arg_.out_act_max_ = maximum;
}
}  // namespace mindspore::kernel
