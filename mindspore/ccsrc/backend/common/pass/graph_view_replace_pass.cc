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

#include "backend/common/pass/graph_view_replace_pass.h"

#include <map>
#include <string>
#include <memory>
#include <vector>
#include "mindspore/core/ops/array_ops.h"
#include "include/common/utils/anfalgo.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "mindspore/core/ops/op_utils.h"
#include "include/backend/optimizer/helper.h"

namespace mindspore {
namespace opt {

static const std::map<std::string, std::string> view_op = {{kStridedSliceOpName, kStridedSliceViewOpName},
                                                           {kTransposeOpName, kTransposeViewOpName}};
constexpr size_t KStridedSliceInputNumWithoutMask = 5;
constexpr size_t KStridedSliceInputWithMask = 10;

bool IsNodeBoundary(const FuncGraphPtr &func_graph, const AnfNodePtr &node) {
  if (func_graph->output() == nullptr) {
    return false;
  }
  const auto &outputs = common::AnfAlgo::GetAllOutput(func_graph->output());
  auto it = std::find(outputs.begin(), outputs.end(), node);
  return (it != outputs.end());
}

bool IsOutSuit(const AnfNodePtr &node, const mindspore::FuncGraphManagerPtr &manager) {
  auto users = manager->node_users()[node];
  for (const auto user : users) {
    auto out = user.first;
    if (!out->cast<CNodePtr>()) {
      continue;
    }
    auto kernel_name = AnfUtils::GetCNodeName(out);
    auto op = view_op.find(kernel_name);
    // Out is not aclnn kernel or out op is in view list, return false
    if (AnfAlgo::GetKernelType(out) != OPAPI_KERNEL || op != view_op.end()) {
      return false;
    }
  }
  return true;
}

bool CheckMaskIsZero(const AnfNodePtrList &inputs) {
  if (inputs.size() == KStridedSliceInputNumWithoutMask) {
    return true;
  }
  if (inputs.size() != KStridedSliceInputWithMask) {
    return false;
  }
  for (size_t i = KStridedSliceInputNumWithoutMask; i < KStridedSliceInputWithMask; i++) {
    if (!inputs[i]->isa<ValueNode>()) {
      return false;
    }
  }
  auto begin_mask = inputs[kIndex4 + 1]->cast<ValueNodePtr>()->value();
  auto end_mask = inputs[kIndex5 + 1]->cast<ValueNodePtr>()->value();
  auto ellipsis_mask = inputs[kIndex6 + 1]->cast<ValueNodePtr>()->value();
  auto new_axis_mask = inputs[kIndex7 + 1]->cast<ValueNodePtr>()->value();
  auto shrink_axis_mask = inputs[kIndex8 + 1]->cast<ValueNodePtr>()->value();
  int64_t begin = 0;
  if (begin_mask->isa<tensor::Tensor>()) {
    begin = *(static_cast<int64_t *>(begin_mask->cast<tensor::TensorPtr>()->data_c()));
  } else {
    begin = GetValue<int64_t>(begin_mask);
  }
  int64_t end = 0;
  if (end_mask->isa<tensor::Tensor>()) {
    end = *(static_cast<int64_t *>(end_mask->cast<tensor::TensorPtr>()->data_c()));
  } else {
    end = GetValue<int64_t>(end_mask);
  }
  int64_t ellipsis = 0;
  if (ellipsis_mask->isa<tensor::Tensor>()) {
    ellipsis = *(static_cast<int64_t *>(ellipsis_mask->cast<tensor::TensorPtr>()->data_c()));
  } else {
    ellipsis = GetValue<int64_t>(ellipsis_mask);
  }
  int64_t new_axis = 0;
  if (new_axis_mask->isa<tensor::Tensor>()) {
    new_axis = *(static_cast<int64_t *>(new_axis_mask->cast<tensor::TensorPtr>()->data_c()));
  } else {
    new_axis = GetValue<int64_t>(new_axis_mask);
  }
  int64_t shrink_axis = 0;
  if (shrink_axis_mask->isa<tensor::Tensor>()) {
    shrink_axis = *(static_cast<int64_t *>(shrink_axis_mask->cast<tensor::TensorPtr>()->data_c()));
  } else {
    shrink_axis = GetValue<int64_t>(shrink_axis_mask);
  }
  if (begin == 0 && end == 0 && ellipsis == 0 && new_axis == 0 && shrink_axis == 0) {
    return true;
  }
  return false;
}

bool GraphViewReplacePass::Run(const FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(func_graph);
  std::vector<AnfNodePtr> node_list = TopoSort(func_graph->get_return());
  auto manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  for (auto &node : node_list) {
    MS_EXCEPTION_IF_NULL(node);
    if (!node->cast<CNodePtr>()) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    auto kernel_name = AnfUtils::GetCNodeName(node);
    auto ops = view_op.find(kernel_name);
    if (ops == view_op.end() || IsNodeBoundary(func_graph, node) || !IsOutSuit(node, manager)) {
      continue;
    }
    if (kernel_name == kStridedSliceOpName) {
      auto inputs = cnode->inputs();
      if (!CheckMaskIsZero(inputs)) {
        // StridedSliceView doesn't support mask with non-zero.
        continue;
      }
    }
    MS_LOG(DEBUG) << "Process view for " << kernel_name;
    // Create view node
    auto inputs = cnode->inputs();
    inputs[0] = NewValueNode(std::make_shared<Primitive>(ops->second));
    auto view_node = func_graph->NewCNode(inputs);
    // Copy attributes
    common::AnfAlgo::CopyNodeAttrs(node, view_node);
    view_node->AddAttr("enable_view", MakeValue(true));
    // Set output
    std::vector<TypeId> outputs_type;
    std::vector<BaseShapePtr> outputs_shape;
    outputs_type.push_back(common::AnfAlgo::GetOutputInferDataType(node, 0));
    outputs_shape.push_back(AnfAlgo::GetOutputDetailShape(node, 0));
    common::AnfAlgo::SetOutputTypeAndDetailShape(outputs_type, outputs_shape, view_node.get());

    // Replace node
    (void)manager->Replace(cnode, view_node);
  }
  return True;
}
}  // namespace opt
}  // namespace mindspore
