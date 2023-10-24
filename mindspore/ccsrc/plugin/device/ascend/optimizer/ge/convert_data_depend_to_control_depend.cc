/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/optimizer/ge/convert_data_depend_to_control_depend.h"

#include <memory>
#include <vector>
#include "ops/framework_ops.h"
#include "ops/other_ops.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace opt {
namespace {
bool IsNoOuputNode(const AnfNodePtr &node) {
  const mindspore::HashSet<PrimitivePtr, PrimitiveHasher, PrimitiveEqual> no_output_prims = {
    prim::kPrimSend, prim::kPrimNPUClearFloatStatusV2};
  if (IsOneOfPrimitiveCNode(node, no_output_prims)) {
    return true;
  }
  return false;
}

bool IsIdentityNNode(const AnfNodePtr &node) {
  const mindspore::HashSet<PrimitivePtr, PrimitiveHasher, PrimitiveEqual> identityN_prims = {
    prim::kPrimMakeTuple, prim::kPrimDepend, prim::kPrimMakeList};
  if (IsOneOfPrimitiveCNode(node, identityN_prims)) {
    return true;
  }
  return false;
}

}  // namespace

const AnfNodePtr ConvertDataDependToControlDepend::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                                           const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(node);

  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  if (!IsIdentityNNode(cnode)) {
    return nullptr;
  }

  MS_LOG(INFO) << "Process node: " << node->fullname_with_scope()
               << ", input node: " << cnode->input(1)->fullname_with_scope();
  auto manager = func_graph->manager();
  if (func_graph->manager() == nullptr) {
    std::vector<FuncGraphPtr> graphs{func_graph};
    FuncGraphManagerPtr new_manager = std::make_shared<FuncGraphManager>(graphs);
    new_manager->AddFuncGraph(func_graph);
  }
  auto node_users = manager->node_users()[node];
  AnfNodePtr return_node = nullptr;
  for (auto node_user : node_users) {
    if (AnfUtils::IsRealKernel(node_user.first)) {
      MS_LOG(DEBUG) << "Node: " << node->fullname_with_scope() << " is used by real kernel "
                    << node_user.first->fullname_with_scope();
      return nullptr;
    }
    if (IsPrimitiveCNode(node_user.first, prim::kPrimReturn)) {
      return_node = node_user.first;
    }
  }

  auto inputs = cnode->inputs();
  auto no_output_node_iter =
    std::find_if(inputs.begin(), inputs.end(), [](const AnfNodePtr &node) { return IsNoOuputNode(node); });
  if (no_output_node_iter == inputs.end()) {
    return nullptr;
  }

  std::vector<AnfNodePtr> identityN_inputs = {inputs[0]};
  AbstractBasePtrList abstract_list;

  std::vector<AnfNodePtr> depend_input = {NewValueNode(std::make_shared<Primitive>(kDependOpName))};

  for (auto iter = inputs.begin() + 1; iter != inputs.end(); ++iter) {
    MS_EXCEPTION_IF_NULL(*iter);
    if (!IsNoOuputNode(*iter) && !HasAbstractMonad(*iter)) {
      identityN_inputs.emplace_back(*iter);
      abstract_list.emplace_back((*iter)->abstract());
    }
  }

  if (identityN_inputs.size() == 1) {
    auto tensor = std::make_shared<tensor::Tensor>(0.0);
    auto kernel_graph = func_graph->cast<KernelGraphPtr>();
    MS_EXCEPTION_IF_NULL(kernel_graph);
    ValueNodePtr value_node = kernel_graph->NewValueNode(tensor->ToAbstract(), tensor);
    kernel_graph->AddValueNodeToGraph(value_node);
    depend_input.emplace_back(value_node);
  } else {
    auto abstract_tuple = std::make_shared<abstract::AbstractTuple>(abstract_list);
    MS_EXCEPTION_IF_NULL(abstract_tuple);
    auto identityN_node = NewCNode(identityN_inputs, func_graph);
    MS_EXCEPTION_IF_NULL(identityN_node);
    identityN_node->set_abstract(abstract_tuple);
    depend_input.emplace_back(identityN_node);
  }

  depend_input.emplace_back(*no_output_node_iter);
  auto depend_node = NewCNode(depend_input, func_graph);
  MS_EXCEPTION_IF_NULL(depend_node);
  depend_node->set_abstract(depend_input[1]->abstract());

  if (return_node != nullptr) {
    // refresh the next return node
    return_node->set_abstract(depend_node->abstract());
  }

  return depend_node;
}
}  // namespace opt
}  // namespace mindspore
