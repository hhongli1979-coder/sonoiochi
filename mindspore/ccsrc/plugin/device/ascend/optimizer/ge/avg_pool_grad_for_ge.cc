/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/optimizer/ge/avg_pool_grad_for_ge.h"

#include <string>
#include <vector>
#include <algorithm>
#include <memory>
#include "backend/common/session/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace opt {
namespace {
constexpr char kPoolDataFormatAttrName[] = "data_format";
constexpr char kPoolKernelSizeAttrName[] = "kernel_size";
constexpr char kPoolStridesAttrName[] = "strides";
constexpr char kPoolPadModeAttrName[] = "pad_mode";
constexpr size_t kAvgPoolGradInputXIndex = 1;
constexpr size_t kAvgPoolGradInputOriginOutIndex = 2;
constexpr size_t kAvgPoolGradInputGradIndex = 3;
}  // namespace

const BaseRef AvgPoolGradForGE::DefinePattern() const {
  VarPtr x1 = std::make_shared<Var>();
  VarPtr x2 = std::make_shared<Var>();
  VarPtr x3 = std::make_shared<Var>();
  return VectorRef({prim::kPrimAvgPoolGrad, x1, x2, x3});
}

const AnfNodePtr AvgPoolGradForGE::Process(const FuncGraphPtr &, const AnfNodePtr &node, const EquivPtr &) const {
  if (node->func_graph() == nullptr) {
    return nullptr;
  }

  auto avg_pool_grad_node = node->cast<CNodePtr>();
  auto kernels = common::AnfAlgo::GetNodeAttr<std::vector<int64_t>>(avg_pool_grad_node, kPoolKernelSizeAttrName);
  auto strides = common::AnfAlgo::GetNodeAttr<std::vector<int64_t>>(avg_pool_grad_node, kPoolStridesAttrName);
  auto format = common::AnfAlgo::GetNodeAttr<std::string>(avg_pool_grad_node, kPoolDataFormatAttrName);
  if (format == "") {
    format = "NCHW";
  }
  auto pad_mode = common::AnfAlgo::GetNodeAttr<std::string>(avg_pool_grad_node, kPoolPadModeAttrName);
  if (pad_mode == "") {
    auto pad_mode_v = common::AnfAlgo::GetNodeAttr<int64_t>(avg_pool_grad_node, kPoolPadModeAttrName);
    pad_mode = pad_mode_v != 0 ? "SAME" : "VALID";
  }
  auto origin_shape = avg_pool_grad_node->input(kAvgPoolGradInputXIndex)->Shape();
  if (origin_shape->IsDynamic()) {
    MS_LOG(EXCEPTION) << "Do not support dynamic AvgPoolGrad in GE backend";
  }
  auto shape_vector = origin_shape->cast<abstract::ShapePtr>()->shape();
  std::vector<int32_t> value_node_data;
  (void)std::transform(shape_vector.begin(), shape_vector.end(), std::back_inserter(value_node_data), LongToInt);
  auto origin_shape_value = MakeValue(value_node_data);
  auto origin_shape_node = NewValueNode(origin_shape_value);
  origin_shape_node->set_abstract(origin_shape_value->ToAbstract());
  auto new_avg_pool_node =
    node->func_graph()->NewCNode({NewValueNode(std::make_shared<Primitive>("AvgPoolGradGe")), origin_shape_node,
                                  avg_pool_grad_node->input(kAvgPoolGradInputGradIndex)});
  common::AnfAlgo::SetNodeAttr(kPoolKernelSizeAttrName, MakeValue<std::vector<int64_t>>(kernels), new_avg_pool_node);
  common::AnfAlgo::SetNodeAttr(kPoolStridesAttrName, MakeValue<std::vector<int64_t>>(strides), new_avg_pool_node);
  common::AnfAlgo::SetNodeAttr(kPoolDataFormatAttrName, MakeValue(format), new_avg_pool_node);
  common::AnfAlgo::SetNodeAttr(kPoolPadModeAttrName, MakeValue(pad_mode), new_avg_pool_node);
  new_avg_pool_node->set_abstract(node->abstract());
  return new_avg_pool_node;
}
}  // namespace opt
}  // namespace mindspore
