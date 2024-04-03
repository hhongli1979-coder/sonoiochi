/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "backend/common/pass/add_attr_to_node/add_attr_to_node_register.h"

namespace mindspore {
namespace opt {
const AnfNodePtr UnstackFusionProcess(const FuncGraphPtr &graph, const AnfNodePtr &node) {
  constexpr auto kAxis = "axis";

  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);

  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);

  size_t axis_idx = ops::GetInputIndexByName(common::AnfAlgo::GetCNodeName(cnode), kAxis);
  if (axis_idx == SIZE_MAX) {
    MS_LOG(ERROR) << "For '" << cnode->fullname_with_scope() << "', can't not find input of axis.";
    return cnode;
  }
  auto axis_node = common::AnfAlgo::GetInputNode(cnode, axis_idx);
  if (!utils::isa<ValueNodePtr>(axis_node)) {
    MS_LOG(ERROR) << "For '" << cnode->fullname_with_scope() << "', axis is not ValueNodePtr.";
    return cnode;
  }
  auto axis_v = ops::GetScalarValue<int64_t>(axis_node->cast<ValueNodePtr>()->value());
  if (!axis_v.has_value()) {
    MS_LOG(ERROR) << "For '" << cnode->fullname_with_scope() << "', axis has not value.";
    return cnode;
  }

  int64_t axis = axis_v.value();
  auto x_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(cnode, kIndex0);
  if (IsDynamicRank(x_shape)) {
    MS_LOG(EXCEPTION) << "Unstack's output is dynamic tuple is not supported";
  }
  if (axis < 0) {
    axis += SizeToLong(x_shape.size());
  }
  int64_t num = x_shape[axis];
  auto num_node = opt::CreateValueNodeWithKernelInfo(graph, MakeValue(num));
  std::vector<AnfNodePtr> new_inputs(cnode->inputs());
  new_inputs[kIndex3] = num_node;
  auto kernel_graph = graph->cast<KernelGraphPtr>();
  MS_EXCEPTION_IF_NULL(kernel_graph);
  auto new_node = kernel_graph->NewCNodeWithInfos(new_inputs, cnode);
  new_node->set_scope(cnode->scope());
  new_node->set_fullname_with_scope(cnode->fullname_with_scope());
  new_node->set_abstract(cnode->abstract());
  new_node->set_inputs(new_inputs);
  return new_node;
}
}  // namespace opt
}  // namespace mindspore
