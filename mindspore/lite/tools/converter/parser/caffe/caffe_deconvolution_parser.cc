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

#include "tools/converter/parser/caffe/caffe_deconvolution_parser.h"
#include <memory>
#include "c_ops/fusion/conv2d_transpose_fusion.h"

namespace mindspore {
namespace lite {
mindspore::PrimitiveC *CaffeDeconvolutionParser::Parse(const caffe::LayerParameter &proto,
                                                       const caffe::LayerParameter &weight) {
  auto primitive_c = new (std::nothrow) mindspore::Conv2dTransposeFusion();
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new Conv2DFusion failed";
    return nullptr;
  }
<<<<<<< HEAD
  deDepthwiseConv2DParam->format = attr->format;
  deDepthwiseConv2DParam->channelIn = attr->channelOut;
  deDepthwiseConv2DParam->channelMultiplier = attr->channelIn / attr->channelOut;
  deDepthwiseConv2DParam->kernelW = attr->kernelW;
  deDepthwiseConv2DParam->kernelH = attr->kernelH;
  deDepthwiseConv2DParam->strideW = attr->strideW;
  deDepthwiseConv2DParam->strideH = attr->strideH;
  deDepthwiseConv2DParam->padMode = attr->padMode;
  deDepthwiseConv2DParam->padUp = attr->padUp;
  deDepthwiseConv2DParam->padDown = attr->padDown;
  deDepthwiseConv2DParam->padLeft = attr->padLeft;
  deDepthwiseConv2DParam->padRight = attr->padRight;
  deDepthwiseConv2DParam->dilateW = attr->dilateW;
  deDepthwiseConv2DParam->dilateH = attr->dilateH;
  deDepthwiseConv2DParam->activationType = attr->activationType;
  delete attr;
  primitive->value.type = schema::PrimitiveType_DeDepthwiseConv2D;
  primitive->value.value = deDepthwiseConv2DParam.release();
  return RET_OK;
}

PrimitiveC *CaffeDeconvolutionParser::ParseLitePrimitive(const caffe::LayerParameter &proto,
                                                         const caffe::LayerParameter &weight) {
  std::unique_ptr<schema::DeConv2DT> attr(new (std::nothrow) schema::DeConv2DT());
=======
>>>>>>> 25a9002ca... IR unify| commits merge to one

  primitive_c->set_format(mindspore::Format::NCHW);
  primitive_c->set_pad_mode(mindspore::PadMode::PAD);

  const caffe::ConvolutionParameter &convParam = proto.convolution_param();
  // parse pad
  std::vector<int64_t> pad(4, 0);
  if (CaffeConvBaseParser::ParsePads(convParam, &pad) != RET_OK) {
    MS_LOG(ERROR) << "ParsePads for " << proto.name().c_str() << " failed";
    return nullptr;
  }
  primitive_c->set_pad_list({pad[0], pad[1], pad[2], pad[3]});

  // parse stride
  std::vector<int64_t> stride(2, 0);
  if (CaffeConvBaseParser::ParseStrides(convParam, &stride) != RET_OK) {
    MS_LOG(ERROR) << "ParseStrides for " << proto.name().c_str() << " failed";
    return nullptr;
  }
  primitive_c->set_stride({stride[0], stride[1]});

  // parse dilation
  std::vector<int64_t> dilation(2, 0);
  if (CaffeConvBaseParser::ParseDilations(convParam, &dilation) != RET_OK) {
    MS_LOG(ERROR) << "ParseDilations for " << proto.name().c_str() << " failed";
    return nullptr;
  }
  primitive_c->set_dilation({dilation[0], dilation[1]});

  // parse kernel
  std::vector<int64_t> kernel(2, 0);
  if (CaffeConvBaseParser::ParseKernels(convParam, &kernel) != RET_OK) {
    MS_LOG(ERROR) << "ParseKernels for " << proto.name().c_str() << " failed";
    return nullptr;
  }
  primitive_c->set_kernel_size({kernel[0], kernel[1]});

<<<<<<< HEAD
  attr->group = CaffeConvBaseParser::ParseGroup(convParam, proto.type());
  auto ret = CaffeConvBaseParser::ParseChannelOut(convParam, &(attr->channelOut));
  if (ret != RET_OK) {
=======
  auto group = CaffeConvBaseParser::ParseGroup(convParam, proto.type());
  primitive_c->set_group(group);

  int32_t channelOut;
  if (CaffeConvBaseParser::ParseChannelOut(convParam, &channelOut) != RET_OK) {
>>>>>>> 25a9002ca... IR unify| commits merge to one
    MS_LOG(ERROR) << "deconv channel get failed";
    return nullptr;
  }
  primitive_c->set_out_channel((int64_t)channelOut);

  auto &weightBlob = weight.blobs(0);
  if (weightBlob.has_shape()) {
    if (group == 1)
      primitive_c->set_in_channel(weightBlob.shape().dim(0) * group);
    else
      primitive_c->set_in_channel(weightBlob.shape().dim(1) * group);
  } else {
    primitive_c->set_in_channel(weightBlob.num() * group);
  }

  //  primitive_c->set_activation_type()?
  //  primitive_c->set_pad()?
  //  primitive_c->set_mode()?

  return primitive_c;
}

CaffeNodeRegistrar g_caffeDeconvolutionParser("Deconvolution", new CaffeDeconvolutionParser());
}  // namespace lite
}  // namespace mindspore
