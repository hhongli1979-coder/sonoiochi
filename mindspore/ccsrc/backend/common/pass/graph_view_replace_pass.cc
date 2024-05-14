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

static const std::map<std::string, std::string> view_op = {
  {kTransposeOpName, kTransposeViewOpName}, {kSplitOpName, kSplitViewOpName}, {kConcatOpName, kConcatViewOpName}};
static const std::set<std::string> op_reverse = {kConcatOpName};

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
    // Out is not aclnn kernel or out op is not in view list, return false
    if (AnfAlgo::GetKernelType(out) != OPAPI_KERNEL || op == view_op.end()) {
      return false;
    }
  }
  return true;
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
    auto out_num = AnfAlgo::GetOutputTensorNum(cnode);
    for (size_t i = 0; i < out_num; i++) {
      outputs_type.push_back(common::AnfAlgo::GetOutputInferDataType(node, i));
      outputs_shape.push_back(AnfAlgo::GetOutputDetailShape(node, i));
    }
    common::AnfAlgo::SetOutputTypeAndDetailShape(outputs_type, outputs_shape, view_node.get());
    if (op_reverse.count(kernel_name)) {
      view_node->EraseAttr("enable_view");
      auto input_num = common::AnfAlgo::GetInputNum(cnode);
      auto kernel_graph = func_graph->cast<KernelGraphPtr>();
      MS_EXCEPTION_IF_NULL(kernel_graph);
      for (size_t i = 0; i < input_num; ++i) {
        auto input = common::AnfAlgo::GetInputNode(cnode, i);
        if (input->isa<CNode>()) {
          kernel_graph->AddRefCorrespondPairs(std::make_pair(input, 0), std::make_pair(view_node, 0));
        }
      }
    }

    // Replace node
    (void)manager->Replace(cnode, view_node);
  }
  return True;
}
}  // namespace opt
}  // namespace mindspore
