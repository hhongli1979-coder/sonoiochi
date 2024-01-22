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
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace opt {
namespace {
AnfNodePtr InsertNoOpForOutput(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_EXCEPTION_IF_NULL(cnode);
  MS_EXCEPTION_IF_NULL(func_graph);
  auto input = cnode->input(1);
  MS_EXCEPTION_IF_NULL(input);
  auto abs = input->abstract();
  auto value_ptr = abs->BuildValue();
  auto new_value_node = NewValueNode(MakeValue(value_ptr));
  MS_EXCEPTION_IF_NULL(new_value_node);
  auto value_abs = new_value_node->value()->ToAbstract();
  MS_EXCEPTION_IF_NULL(value_abs);
  new_value_node->set_abstract(value_abs);
  new_value_node->set_kernel_info(std::make_shared<device::KernelInfo>());
  cnode->set_input(1, new_value_node);
  std::vector<AnfNodePtr> new_node_inputs = {NewValueNode(std::make_shared<Primitive>(prim::kPrimUpdateState->name())),
                                             cnode};
  auto no_op = NewCNode(new_node_inputs, func_graph);
  MS_EXCEPTION_IF_NULL(no_op);
  common::AnfAlgo::SetNodeAttr(kAttrSkipNopOpAddr, MakeValue(true), cnode);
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
  CNodePtr cnode = node->cast<CNodePtr>();
  if (common::AnfAlgo::HasNodeAttr(kAttrVisited, cnode)) {
    return nullptr;
  }
  auto no_op = InsertNoOpForOutput(func_graph, cnode);
  auto kernel_graph = func_graph->cast<std::shared_ptr<session::KernelGraph>>();
  if (kernel_graph != nullptr) {
    auto return_node = func_graph->get_return();
    MS_EXCEPTION(return_node);
    auto input = return_node->input(1);
    MS_EXCEPTION(input);
    if (input != node) {
      kernel_graph->ReplaceNode(input, no_op);
    }
  }
  return no_op;
}
}  // namespace opt
}  // namespace mindspore
