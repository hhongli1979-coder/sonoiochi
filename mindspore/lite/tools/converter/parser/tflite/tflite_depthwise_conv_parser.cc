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

#include "tools/converter/parser/tflite/tflite_depthwise_conv_parser.h"
#include <vector>
#include <memory>
#include "c_ops/depthwise_conv2d.h"

namespace mindspore {
namespace lite {
lite::PrimitiveC *TfliteDepthwiseConv2DParser::ParseLitePrimitive(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                                  const std::unique_ptr<tflite::ModelT> &tflite_model) {
  MS_LOG(DEBUG) << "parse TfliteDepthwiseConv2DParser";
  std::unique_ptr<schema::DepthwiseConv2DT> attr = std::make_unique<schema::DepthwiseConv2DT>();
  const auto &tflite_subgraph = tflite_model->subgraphs.front();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return nullptr;
  }

  const auto &tflite_attr = tflite_op->builtin_options.AsDepthwiseConv2DOptions();
  if (tflite_attr == nullptr) {
    MS_LOG(ERROR) << "get op de attr failed";
    return nullptr;
  }
  attr->strideW = tflite_attr->stride_w;
  attr->strideH = tflite_attr->stride_h;
  attr->dilateH = tflite_attr->dilation_h_factor;
  attr->dilateW = tflite_attr->dilation_w_factor;
  attr->padMode = GetPadMode(tflite_attr->padding);
  attr->format = schema::Format::Format_NHWC;
  attr->activationType = GetActivationFunctionType(tflite_attr->fused_activation_function);
  attr->hasBias = true;
  attr->channelMultiplier = tflite_attr->depth_multiplier;

  // get the data tensor
  auto data_index = tflite_op->inputs[1];
  const auto &data_tensor = tflite_subgraph->tensors[data_index];
  if (data_tensor == nullptr) {
    MS_LOG(ERROR) << "the data tensor is null";
    return nullptr;
  }
  auto data_shape = data_tensor->shape;
  attr->channelIn = data_shape[3];

  // get the weight tensor
  auto weight_index = tflite_op->inputs[1];
  const auto &weight_tensor = tflite_subgraph->tensors[weight_index];
  if (weight_tensor == nullptr) {
    MS_LOG(ERROR) << "the weight tensor is null";
    return nullptr;
  }
  auto weight_shape = weight_tensor->shape;
  attr->kernelH = weight_shape[1];
  attr->kernelW = weight_shape[2];

  // calculate pad params
  std::vector<int64_t> params;
  int status =
    getPaddingParam(data_tensor, attr->padMode, attr->strideH, attr->strideW, attr->kernelH, attr->kernelW, &params);
  if (status != RET_OK && status != RET_NO_CHANGE) {
    MS_LOG(ERROR) << "get padding params failed";
    return nullptr;
  } else if (status == RET_OK) {
    attr->padUp = params.at(0);
    attr->padDown = params.at(1);
    attr->padLeft = params.at(2);
    attr->padRight = params.at(3);
  }

  auto primitive = std::make_unique<schema::PrimitiveT>();
  primitive->value.type = schema::PrimitiveType_DepthwiseConv2D;
  primitive->value.value = attr.release();
  return PrimitiveC::Create(primitive.release());
}

mindspore::PrimitiveC *TfliteDepthwiseConv2DParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                          const std::unique_ptr<tflite::ModelT> &tflite_model) {
  MS_ASSERT(tflite_op != nullptr);
  MS_ASSERT(tflite_model != nullptr);

  auto primitive_c = new (std::nothrow) mindspore::DepthWiseConv2D();
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new DepthWiseConv2D failed";
    return nullptr;
  }

  const auto &tflite_subgraph = tflite_model->subgraphs.front();
  if (tflite_subgraph == nullptr) {
    MS_LOG(ERROR) << "tflite_subgraph is nullptr";
    return nullptr;
  }
  const auto &tflite_attr = tflite_op->builtin_options.AsDepthwiseConv2DOptions();
  if (tflite_attr == nullptr) {
    MS_LOG(ERROR) << "get op de attr failed";
    return nullptr;
  }

  primitive_c->set_group(tflite_attr->depth_multiplier);
  primitive_c->set_format(mindspore::Format_NHWC);
  primitive_c->set_stride({tflite_attr->stride_h, tflite_attr->stride_w});
  primitive_c->set_dilation({tflite_attr->dilation_h_factor, tflite_attr->dilation_w_factor});

  // get padMode
  auto padMode = GetPadModeMS(tflite_attr->padding);
  primitive_c->set_pad_mode(padMode);

  // get the weight tensor
  const auto &weight_tensor = tflite_subgraph->tensors.at(tflite_op->inputs[1]);
  if (weight_tensor == nullptr) {
    MS_LOG(ERROR) << "the weight tensor is null";
    return nullptr;
  }
  auto weight_shape = weight_tensor->shape;
  primitive_c->set_kernel_size({weight_shape[1], weight_shape[2]});

  // get the pa tensor
  const auto &data_tensor = tflite_subgraph->tensors.at(tflite_op->inputs[0]);
  if (data_tensor == nullptr) {
    MS_LOG(ERROR) << "data_tensor is nullptr";
    return nullptr;
  }
  auto data_shape = data_tensor->shape;
  primitive_c->set_out_channel(data_shape[3] * tflite_attr->depth_multiplier);

  // calculate pad params
  std::vector<int64_t> params;
  int status = getPaddingParam(data_tensor, GetPadMode(tflite_attr->padding), tflite_attr->stride_h,
                               tflite_attr->stride_w, weight_shape[1], weight_shape[2], &params);
  if (status != RET_OK && status != RET_NO_CHANGE) {
    MS_LOG(ERROR) << "get padding params failed";
    return nullptr;
  } else if (status == RET_OK) {
    primitive_c->set_pad(params);
  }

  return primitive_c;
}

TfliteNodeRegister g_tfliteDepthwiseConv2DParser(tflite::BuiltinOperator_DEPTHWISE_CONV_2D,
                                                 new TfliteDepthwiseConv2DParser());
}  // namespace lite
}  // namespace mindspore
