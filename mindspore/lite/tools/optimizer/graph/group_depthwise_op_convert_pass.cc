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
#include "tools/optimizer/graph/group_depthwise_op_convert_pass.h"
#include <vector>
#include <memory>
#include <algorithm>
#include "c_ops/fusion/conv2d_fusion.h"
#include "c_ops/fusion/depthwise_conv2d_fusion.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "src/tensor.h"
#include "tools/converter/quantizer/quant_cast.h"
#include "src/common/log_adapter.h"
#include "securec/include/securec.h"

namespace mindspore::opt {
namespace {
constexpr size_t kConvWeightIndex = 2;
constexpr size_t kConvInputIndex = 1;
void ConvertDepthWiseConvToConv(const std::shared_ptr<mindspore::DepthWiseConv2DFusion> &depth_wise_conv,
                                const std::shared_ptr<mindspore::Conv2DFusion> &conv) {
  MS_ASSERT(depth_wise_conv != nullptr && conv != nullptr);
  if (depth_wise_conv->GetAttr(kFormat) != nullptr) {
    conv->set_format(depth_wise_conv->get_format());
  }
  if (depth_wise_conv->GetAttr(kStride) != nullptr) {
    conv->set_stride(depth_wise_conv->get_stride());
  }
  if (depth_wise_conv->GetAttr(kPadMode) != nullptr) {
    conv->set_pad_mode(depth_wise_conv->get_pad_mode());
  }
  if (depth_wise_conv->GetAttr(kPad) != nullptr) {
    conv->set_pad(depth_wise_conv->get_pad());
  }
  if (depth_wise_conv->GetAttr(kDilation) != nullptr) {
    conv->set_dilation(depth_wise_conv->get_dilation());
  }
  if (depth_wise_conv->GetAttr(kMode) != nullptr) {
    conv->set_mode(depth_wise_conv->get_mode());
  }
  if (depth_wise_conv->GetAttr(kPads) != nullptr) {
    conv->set_pad_list(depth_wise_conv->get_pads());
  }
  if (depth_wise_conv->GetAttr(kActivationType) != nullptr) {
    conv->set_activation_type(depth_wise_conv->get_activation_type());
  }
}
}  // namespace
bool GroupDepthwiseOpConvertPass::Run(const FuncGraphPtr &graph) {
  auto node_list = TopoSort(graph->get_return());
  for (auto &node : node_list) {
    if (!utils::isa<CNode>(node)) {
      continue;
    }
    if (!CheckPrimitiveType(node, prim::kPrimDepthWiseConv2DFusion)) {
      continue;
    }

    auto depthwise_cnode = node->cast<CNodePtr>();
    auto prim_node = depthwise_cnode->input(0);
    MS_ASSERT(prim_node != nullptr);
    auto prim_value_node = prim_node->cast<ValueNodePtr>();
    MS_ASSERT(prim_value_node != nullptr && prim_value_node->value != nullptr);
    auto depthwise_primitivec = prim_value_node->value()->cast<std::shared_ptr<mindspore::DepthWiseConv2DFusion>>();
    if (depthwise_primitivec == nullptr) {
      MS_LOG(ERROR) << "the input of depthwiseConv2d is null";
      return false;
    }

    auto data_node = depthwise_cnode->input(kConvInputIndex)->abstract();
    if (data_node == nullptr) {
      MS_LOG(ERROR) << "the node input is invalid.";
      return false;
    }
    auto data_shape = utils::cast<abstract::ShapePtr>(data_node->GetShapeTrack())->shape();
    if (data_shape.empty()) {
      MS_LOG(DEBUG) << "the tensor's shape is dynamic.";
      return true;
    }
    auto weight_data_node = depthwise_cnode->input(kConvWeightIndex)->abstract();
    if (weight_data_node == nullptr) {
      MS_LOG(ERROR) << "the weight node input is invalid.";
      return false;
    }
    auto weight_shape = utils::cast<abstract::ShapePtr>(weight_data_node->GetShapeTrack())->shape();
    if (weight_shape.empty()) {
      MS_LOG(DEBUG) << "the weight's shape is dynamic.";
      return true;
    }
    if ((data_shape[3] == 1) || (data_shape[3] != weight_shape[3])) {
      //      auto conv_attr = std::make_unique<schema::Conv2DT>();
      //      if (conv_attr == nullptr) {
      //        MS_LOG(ERROR) << "conv_attr is null";
      //        return false;
      //      }
      auto conv = std::make_shared<mindspore::Conv2DFusion>();
      MS_ASSERT(conv != nullptr);
      conv->Init(data_shape[3], weight_shape[3], depthwise_primitivec->get_kernel_size());
      ConvertDepthWiseConvToConv(depthwise_primitivec, conv);
      conv->set_group(data_shape[3]);
      prim_value_node->set_value(conv);
      MS_ASSERT(depthwise_cnode->inputs().size() > kConvWeightIndex);
      auto weight_node = depthwise_cnode->input(kConvWeightIndex);
      MS_ASSERT(weight_node != nullptr);
      auto weight_value = GetLiteParamValue(weight_node);
      if (weight_value == nullptr) {
        MS_LOG(ERROR) << "weight node must param value";
        return false;
      }
      MS_ASSERT(weight_value->tensor_type() == TypeId::kNumberTypeFloat32 ||
                weight_value->tensor_type() == TypeId::kNumberTypeInt8);
      lite::STATUS status;
      schema::Format weight_dst_format = schema::Format::Format_CHWK;
      weight_value->set_format(schema::Format_KHWC);
      status = TransFilterFormat(weight_value, weight_dst_format);
      if (status == RET_OK) {
        weight_value->set_format(weight_dst_format);
      } else {
        MS_LOG(ERROR) << "TransFilter " << EnumNameFormat(schema::EnumValuesFormat()[weight_value->format()]) << "To"
                      << EnumNameFormat(weight_dst_format) << " failed, node : " << node->fullname_with_scope();
        return false;
      }
      auto type_id = static_cast<TypeId>(weight_value->tensor_type());
      auto type_ptr = TypeIdToType(type_id);
      auto shape = weight_value->tensor_shape();
      std::vector<int64_t> shape_vector;
      (void)std::transform(shape.begin(), shape.end(), std::back_inserter(shape_vector),
                           [](const int32_t &value) { return static_cast<int64_t>(value); });
      auto abstract_tensor = std::make_shared<abstract::AbstractTensor>(type_ptr, shape_vector);
      weight_node->set_abstract(abstract_tensor);
    }
  }
  return true;
}
}  // namespace mindspore::opt
