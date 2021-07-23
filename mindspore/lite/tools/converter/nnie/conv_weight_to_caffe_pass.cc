/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#include "conv_weight_to_caffe_pass.h"
#include <vector>
#include "ops/op_utils.h"
#include "ops/transpose.h"
#include "common/data_transpose_utils.h"

namespace mindspore::opt {
constexpr size_t kConvWeightIndex = 2;
STATUS ConvWeightToCaffe::ConvWeightFormatTrans(const FuncGraphPtr &graph, bool is_reset) {
  MS_ASSERT(graph != nullptr);
  auto node_list = TopoSort(graph->get_return());
  for (auto &node : node_list) {
    if (!utils::isa<CNodePtr>(node)) {
      continue;
    }
    if (!nnie::CheckPrimitiveType(node, prim::kPrimConv2DFusion) &&
        !nnie::CheckPrimitiveType(node, prim::kPrimConv2dTransposeFusion)) {
      continue;
    }
    auto conv_cnode = node->cast<CNodePtr>();
    MS_ASSERT(conv_cnode->inputs().size() > kConvWeightIndex);
    auto prim = GetValueNode<PrimitivePtr>(conv_cnode->input(0));
    if (prim == nullptr) {
      MS_LOG(ERROR) << "Invalid anfnode, which don't have primitive.";
      return lite::RET_ERROR;
    }
    auto weight_node = conv_cnode->input(kConvWeightIndex);
    MS_ASSERT(weight_node != nullptr);
    auto weight_value = nnie::GetTensorInfo(weight_node);
    if (weight_value == nullptr) {
      MS_LOG(ERROR) << "weight node must param value";
      return false;
    }
    MS_ASSERT(weight_value->tensor_type() == TypeId::kNumberTypeFloat32 ||
              weight_value->tensor_type() == TypeId::kNumberTypeUInt8);
    auto value_ptr = prim->GetAttr(ops::kFormat);
    auto weight_src_format = static_cast<mindspore::Format>(GetValue<int64_t>(value_ptr));
    if (weight_src_format == mindspore::NHWC) {
      weight_src_format = mindspore::KHWC;
    }
    mindspore::Format weight_dst_format = mindspore::KCHW;
    if (is_reset) {
      weight_dst_format = weight_src_format;
      weight_src_format = mindspore::KCHW;
    }
    auto status = nnie::TransFilterFormat(weight_value, weight_src_format, weight_dst_format);
    if (status != lite::RET_OK) {
      MS_LOG(ERROR) << "trans conv weight failed.";
      return lite::RET_ERROR;
    }
    auto type_id = static_cast<TypeId>(weight_value->data_type());
    auto shape = weight_value->shape();
    std::vector<int64_t> shape_vector(shape.begin(), shape.end());
    auto abstract = nnie::CreateTensorAbstract(shape_vector, type_id);
    if (abstract == nullptr) {
      MS_LOG(ERROR) << "Create tensor abstarct failed";
      return RET_ERROR;
    }
    weight_node->set_abstract(abstract);
  }
  return RET_OK;
}

bool ConvWeightToCaffe::RunReset(const FuncGraphPtr &graph) {
  MS_ASSERT(func_graph != nullptr);
  auto status = ConvWeightFormatTrans(graph, true);
  if (status != lite::RET_OK) {
    MS_LOG(ERROR) << "Conv2D weight FormatTrans failed: " << status;
    return false;
  }
  return true;
}

bool ConvWeightToCaffe::Run(const FuncGraphPtr &graph) {
  MS_ASSERT(graph != nullptr);
  auto status = ConvWeightFormatTrans(graph, false);
  if (status != lite::RET_OK) {
    MS_LOG(ERROR) << "Conv2D weight FormatTrans failed: " << status;
    return false;
  }
  return true;
}
}  // namespace mindspore::opt
