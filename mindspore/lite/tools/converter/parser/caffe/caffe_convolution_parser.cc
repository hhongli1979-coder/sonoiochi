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

#include "tools/converter/parser/caffe/caffe_convolution_parser.h"
#include <memory>
#include "c_ops/fusion/conv2d_fusion.h"
#include "c_ops/fusion/depthwise_conv2d_fusion.h"

namespace mindspore {
namespace lite {
mindspore::PrimitiveC *CaffeConvolutionParser::Parse(const caffe::LayerParameter &proto,
                                                     const caffe::LayerParameter &weight) {
  const caffe::ConvolutionParameter &convParam = proto.convolution_param();

  // parse kernel
  std::vector<int64_t> kernel(2, 0);
  if (CaffeConvBaseParser::ParseKernels(convParam, &kernel) != RET_OK) {
    MS_LOG(ERROR) << "ParseKernels for " << proto.name().c_str() << " failed";
    return nullptr;
  }

  // parse stride
  std::vector<int64_t> stride(2, 0);
  if (CaffeConvBaseParser::ParseStrides(convParam, &stride) != RET_OK) {
    MS_LOG(ERROR) << "ParseStrides for " << proto.name().c_str() << " failed";
    return nullptr;
  }

  // parse dilation
  std::vector<int64_t> dilation(2, 0);
  if (CaffeConvBaseParser::ParseDilations(convParam, &dilation) != RET_OK) {
    MS_LOG(ERROR) << "ParseDilations for " << proto.name().c_str() << " failed";
    return nullptr;
  }

  // parse pad
  std::vector<int64_t> pad(4, 0);
  if (CaffeConvBaseParser::ParsePads(convParam, &pad) != RET_OK) {
    MS_LOG(ERROR) << "ParsePads for " << proto.name().c_str() << " failed";
    return nullptr;
  }

  // parse channelOut
  int channel_out = 0;
  if (CaffeConvBaseParser::ParseChannelOut(convParam, &channel_out) != RET_OK) {
    MS_LOG(ERROR) << "conv channel out failed";
    return nullptr;
  }

  // parse group
  auto group = CaffeConvBaseParser::ParseGroup(convParam, proto.type());

  if (weight.blobs_size() < 1) {
    MS_LOG(ERROR) << "conv weight blob is empty";
    return nullptr;
  }
  auto &weightBlob = weight.blobs(0);
  auto channelIn = 1;
  if (weightBlob.has_shape()) {
    channelIn = weightBlob.shape().dim(1) * group;
  } else {
    channelIn = weightBlob.channels() * group;
  }

  auto primitive_c = new (std::nothrow) mindspore::Conv2DFusion();
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new Conv2DFusion failed";
    return nullptr;
  }
  primitive_c->set_pad({0, 0, 0, 0});
  primitive_c->set_kernel_size(kernel);
  primitive_c->set_stride(stride);
  primitive_c->set_dilation(dilation);
  primitive_c->set_pad_list(pad);
  primitive_c->set_group(group);
  primitive_c->set_in_channel(channelIn);
  primitive_c->set_out_channel(channel_out);
  primitive_c->set_pad_mode(mindspore::PadMode::PAD);
  primitive_c->set_format(mindspore::Format::NCHW);
  // primitive_c->set_activation_type();
  // primitive_c->set_mode();
  return primitive_c;
}

CaffeNodeRegistrar g_caffeConvolutionParser("Convolution", new CaffeConvolutionParser());
}  // namespace lite
}  // namespace mindspore
