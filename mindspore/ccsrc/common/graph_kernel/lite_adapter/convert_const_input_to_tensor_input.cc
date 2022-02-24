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
#include "common/graph_kernel/lite_adapter/convert_const_input_to_tensor_input.h"

#include <string>
#include <memory>
#include <set>

#include "utils/anf_utils.h"
#include "utils/convert_utils.h"

namespace mindspore::graphkernel {
namespace {
AnfNodePtr CreateTensorInput(const FuncGraphPtr &func_graph, const AnfNodePtr &input_node) {
  auto value = input_node->cast<ValueNodePtr>()->value();
  MS_EXCEPTION_IF_NULL(value);
  tensor::TensorPtr tensor_ptr = nullptr;
  if (value->isa<Scalar>()) {
    tensor_ptr = ScalarToTensor(value->cast<ScalarPtr>());
  } else {
    tensor_ptr = ScalarTupleToTensor(value->cast<ValueTuplePtr>());
  }
  MS_EXCEPTION_IF_NULL(tensor_ptr);
  auto tensor_input = std::make_shared<ValueNode>(tensor_ptr);
  MS_EXCEPTION_IF_NULL(tensor_input);
  tensor_input->set_abstract(tensor_ptr->ToAbstract());
  return tensor_input;
}
}  // namespace

AnfNodePtr ConvertConstInputToTensorInput::ConstInputToTensorInput(const FuncGraphPtr &func_graph,
                                                                   const CNodePtr &cnode) const {
  const std::set<std::string> no_need_to_convert_nodes = {kStackOpName};
  auto node_type = AnfUtils::GetCNodeName(cnode);
  if (no_need_to_convert_nodes.find(node_type) != no_need_to_convert_nodes.end()) {
    return nullptr;
  }
  for (size_t i = 1; i < cnode->size(); ++i) {
    auto &input_node = cnode->input(i);
    if (IsValueNode<Scalar>(input_node) || IsValueNode<ValueTuple>(input_node)) {
      auto tensor_input = CreateTensorInput(func_graph, input_node);
      cnode->set_input(i, tensor_input);
    }
  }
  return nullptr;
}

const AnfNodePtr ConvertConstInputToTensorInput::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                                         const EquivPtr &) const {
  if (node == nullptr || func_graph == nullptr || IsPrimitiveCNode(node, prim::kPrimTupleGetItem) ||
      IsPrimitiveCNode(node, prim::kPrimMakeTuple)) {
    return nullptr;
  }
  if (!node->isa<CNode>()) {
    return nullptr;
  }
  return ConstInputToTensorInput(func_graph, node->cast<CNodePtr>());
}
}  // namespace mindspore::graphkernel
