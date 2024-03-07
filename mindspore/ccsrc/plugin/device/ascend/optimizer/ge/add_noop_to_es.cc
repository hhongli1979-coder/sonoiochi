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
#include "plugin/device/ascend/optimizer/ge/add_noop_to_es.h"
#include "ops/array_ops.h"
#include "ops/auto_generate/gen_ops_primitive.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "mindspore/core/ops/framework_ops.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace opt {
namespace {
AnfNodePtr InsertNoOpForOutput(const FuncGraphPtr &func_graph, const AnfNodePtr &node) {
  CNodePtr cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  if (common::AnfAlgo::HasNodeAttr(kAttrVisited, cnode)) {
    return nullptr;
  }
  auto input = cnode->input(1);
  MS_EXCEPTION_IF_NULL(input);
  auto abs = input->abstract();
  auto value_ptr = abs->BuildValue();
  auto kernel_graph = func_graph->cast<std::shared_ptr<session::KernelGraph>>();
  MS_EXCEPTION_IF_NULL(kernel_graph);
  auto new_value_node = kernel_graph->NewValueNode(value_ptr);
  MS_EXCEPTION_IF_NULL(new_value_node);
  cnode->set_input(1, new_value_node);
  std::vector<AnfNodePtr> new_node_inputs = {NewValueNode(std::make_shared<Primitive>(prim::kPrimUpdateState->name())),
                                             cnode};
  auto no_op = NewCNode(new_node_inputs, func_graph);
  MS_EXCEPTION_IF_NULL(no_op);
  auto return_node = func_graph->get_return();
  MS_EXCEPTION_IF_NULL(return_node);
  auto ret_input = return_node->input(1);
  MS_EXCEPTION_IF_NULL(ret_input);
  if (ret_input != node) {
    kernel_graph->ReplaceNode(ret_input, no_op);
  }
  common::AnfAlgo::SetNodeAttr(kAttrVisited, MakeValue(true), cnode);
  common::AnfAlgo::SetNodeAttr(kAttrNotRemoveNoOp, MakeValue(true), no_op);
  return no_op;
}
}  // namespace

const BaseRef AddNoOpToES::DefinePattern() const {
  VarPtr Xs = std::make_shared<SeqVar>();
  return VectorRef({prim::kPrimEmbeddingApplyAdam, Xs});
}

const AnfNodePtr AddNoOpToES::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node, const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(node);
  auto no_op = InsertNoOpForOutput(func_graph, node);
  return no_op;
}
}  // namespace opt
}  // namespace mindspore
