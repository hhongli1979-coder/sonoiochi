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
#include "tools/optimizer/graph/msprimitivec_to_liteprimitivec_pass.h"
#include <memory>
#include "tools/optimizer/common/gllo_utils.h"
#include "mindspore/lite/include/errorcode.h"
#include "src/ops/primitive_c.h"
#include "src/ops/conv2d.h"
#include "src/ops/depthwise_conv2d.h"
#include "src/ops/pooling.h"
#include "src/ops/reshape.h"
#include "src/ops/softmax.h"
#include "c_ops/primitive_c.h"
#include "c_ops/conv2d.h"
#include "c_ops/depthwise_conv2d.h"
#include "c_ops/avg_pool.h"
#include "c_ops/reshape.h"
#include "c_ops/softmax.h"

namespace mindspore::opt {

bool MsprimitivecToLiteprimitivecPass::Run(const FuncGraphPtr &func_graph) {
  MS_ASSERT(func_graph != nullptr);
  auto manager = func_graph->manager();
  MS_ASSERT(manager != nullptr);
  auto node_list = TopoSort(func_graph->get_return());
  for (auto &node : node_list) {
    if (!utils::isa<CNodePtr>(node)) {
      continue;
    }
    auto cnode = utils::cast<CNodePtr>(node);
    auto value = cnode->input(0)->cast<ValueNodePtr>()->value();
    if (!utils::isa<std::shared_ptr<mindspore::PrimitiveC>>(value)) {
      continue;
    }
    auto ms_primitive = utils::cast<std::shared_ptr<mindspore::PrimitiveC>>(value);
    auto primitiveT = std::make_unique<schema::PrimitiveT>();
    if (primitiveT == nullptr) {
      MS_LOG(ERROR) << "op->primitive is null";
      return false;
    }
    if (ms_primitive->name() == kNameConv2D) {
      std::unique_ptr<schema::Conv2DT> attr = std::make_unique<schema::Conv2DT>();
      if (attr == nullptr) {
        MS_LOG(ERROR) << "new op failed";
        return false;
      }
      auto ms_conv2d_primitive = ((mindspore::Conv2D *)ms_primitive.get());
      attr->kernelH = ms_conv2d_primitive->get_kernel_size().at(0);
      attr->kernelW = ms_conv2d_primitive->get_kernel_size().at(1);
      attr->group = 1;
      attr->strideH = ms_conv2d_primitive->get_stride().at(0);
      attr->strideW = ms_conv2d_primitive->get_stride().at(1);
      attr->dilateH = ms_conv2d_primitive->get_dilation().at(0);
      attr->dilateW = ms_conv2d_primitive->get_dilation().at(0);
      if (ms_conv2d_primitive->get_pad_mode() == "same") {
        attr->padMode = schema::PadMode_SAME_UPPER;
      } else if (ms_conv2d_primitive->get_pad_mode() == "valid") {
        attr->padMode = schema::PadMode_VALID;
      } else {
        attr->padMode = schema::PadMode_NOTSET;
      }
      attr->format = schema::Format::Format_NHWC;
      attr->activationType = schema::ActivationType_RELU6;
      attr->hasBias = true;

      attr->channelOut = ms_conv2d_primitive->get_output_channel();
      attr->padUp = ms_conv2d_primitive->get_pad().at(0);
      attr->padDown = ms_conv2d_primitive->get_pad().at(1);
      attr->padLeft = ms_conv2d_primitive->get_pad().at(2);
      attr->padRight = ms_conv2d_primitive->get_pad().at(3);

      primitiveT->value.type = schema::PrimitiveType_Conv2D;
      primitiveT->value.value = attr.release();
      auto conv2d_primitive = std::make_shared<lite::Conv2D>(primitiveT.release());
      cnode->input(0)->cast<ValueNodePtr>()->set_value(conv2d_primitive);
    } else if (ms_primitive->name() == kNameDepthWiseConv2D) {
      std::unique_ptr<schema::DepthwiseConv2DT> attr = std::make_unique<schema::DepthwiseConv2DT>();
      if (attr == nullptr) {
        MS_LOG(ERROR) << "new op failed";
        return false;
      }
      auto ms_depthwise_conv2d_primitive = ((mindspore::DepthWiseConv2D *)ms_primitive.get());
      attr->channelMultiplier = ms_depthwise_conv2d_primitive->get_group();
      attr->kernelH = ms_depthwise_conv2d_primitive->get_kernel_size().at(0);
      attr->kernelW = ms_depthwise_conv2d_primitive->get_kernel_size().at(1);
      attr->strideH = ms_depthwise_conv2d_primitive->get_stride().at(0);
      attr->strideW = ms_depthwise_conv2d_primitive->get_stride().at(1);
      attr->dilateH = ms_depthwise_conv2d_primitive->get_dilation().at(0);
      attr->dilateW = ms_depthwise_conv2d_primitive->get_dilation().at(0);
      if (ms_depthwise_conv2d_primitive->get_pad_mode() == "same") {
        attr->padMode = schema::PadMode_SAME_UPPER;
      } else if (ms_depthwise_conv2d_primitive->get_pad_mode() == "valid") {
        attr->padMode = schema::PadMode_VALID;
      } else {
        attr->padMode = schema::PadMode_NOTSET;
      }
      attr->format = schema::Format::Format_NHWC;
      attr->activationType = schema::ActivationType_RELU6;
      attr->hasBias = true;

      attr->padUp = ms_depthwise_conv2d_primitive->get_pad().at(0);
      attr->padDown = ms_depthwise_conv2d_primitive->get_pad().at(1);
      attr->padLeft = ms_depthwise_conv2d_primitive->get_pad().at(2);
      attr->padRight = ms_depthwise_conv2d_primitive->get_pad().at(3);
      primitiveT->value.type = schema::PrimitiveType_DepthwiseConv2D;
      primitiveT->value.value = attr.release();
      auto depthwise_conv2d_primitive = std::make_shared<lite::DepthwiseConv2D>(primitiveT.release());
      cnode->input(0)->cast<ValueNodePtr>()->set_value(depthwise_conv2d_primitive);
    } else if (ms_primitive->name() == kNameAvgPool) {
      std::unique_ptr<schema::PoolingT> attr = std::make_unique<schema::PoolingT>();
      if (attr == nullptr) {
        MS_LOG(ERROR) << "new op failed";
        return false;
      }
      auto ms_avg_pool_primitive = ((mindspore::AvgPool *)ms_primitive.get());
      attr->windowH = ms_avg_pool_primitive->get_kernel_size().at(0);
      attr->windowW = ms_avg_pool_primitive->get_kernel_size().at(1);
      attr->strideH = ms_avg_pool_primitive->get_strides().at(0);
      attr->strideW = ms_avg_pool_primitive->get_strides().at(1);
      attr->padMode = schema::PadMode_SAME_UPPER;
      attr->format = schema::Format::Format_NHWC;
      if (ms_avg_pool_primitive->get_padding() == "same") {
        attr->padMode = schema::PadMode_SAME_UPPER;
      } else if (ms_avg_pool_primitive->get_padding() == "valid") {
        attr->padMode = schema::PadMode_VALID;
      } else {
        attr->padMode = schema::PadMode_NOTSET;
      }

      attr->padUp = 0;
      attr->padDown = 0;
      attr->padLeft = 0;
      attr->padRight = 0;
      primitiveT->value.type = schema::PrimitiveType_Pooling;
      primitiveT->value.value = attr.release();
      auto pooling_primitive = std::make_shared<lite::Pooling>(primitiveT.release());
      cnode->input(0)->cast<ValueNodePtr>()->set_value(pooling_primitive);
    } else if (ms_primitive->name() == kNameReshape) {
      std::unique_ptr<schema::ReshapeT> attr = std::make_unique<schema::ReshapeT>();
      if (attr == nullptr) {
        MS_LOG(ERROR) << "new op failed";
        return false;
      }
      attr->format = schema::Format_NHWC;
      primitiveT->value.type = schema::PrimitiveType_Reshape;
      primitiveT->value.value = attr.release();
      auto reshape_primitive = std::make_shared<lite::Reshape>(primitiveT.release());
      cnode->input(0)->cast<ValueNodePtr>()->set_value(reshape_primitive);
    } else if (ms_primitive->name() == kNameSoftMax) {
      std::unique_ptr<schema::SoftMaxT> attr = std::make_unique<schema::SoftMaxT>();
      if (attr == nullptr) {
        MS_LOG(ERROR) << "new op failed";
        return false;
      }
      auto ms_softmax_primitive = ((mindspore::SoftMax *)ms_primitive.get());
      attr->axis = ms_softmax_primitive->get_axis().at(0);
      primitiveT->value.type = schema::PrimitiveType_SoftMax;
      primitiveT->value.value = attr.release();
      auto softmax_primitive = std::make_shared<lite::SoftMax>(primitiveT.release());
      cnode->input(0)->cast<ValueNodePtr>()->set_value(softmax_primitive);
    } else {
      MS_LOG(ERROR) << "ms primitive to lite primitive is not supported for op: " << ms_primitive->name();
      return false;
    }
  }
  return true;
}
}  // namespace mindspore::opt
