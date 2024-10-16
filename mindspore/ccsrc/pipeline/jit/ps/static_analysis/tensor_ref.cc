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

#include "pipeline/jit/ps/static_analysis/tensor_ref.h"
#include <string>
#include <memory>
#include <vector>
#include "mindspore/ops/op_def/framework_ops.h"
#include "mindspore/ops/op_def/sequence_ops.h"

namespace mindspore {
namespace pipeline {
FuncGraphPtr GetFuncGraph(const CNodePtr &cnode) {
  if (cnode != nullptr && !cnode->empty()) {
    return GetValueNode<FuncGraphPtr>(cnode->input(0));
  }
  if (IsPrimitiveCNode(cnode, prim::kPrimPartial)) {
    return GetValueNode<FuncGraphPtr>(cnode->input(1));
  }
  return nullptr;
}

int64_t GetParamIndex(const FuncGraphPtr &func, const AnfNodePtr &node) {
  int64_t param_index = -1;
  auto params = func->parameters();
  for (size_t i = 0; i < params.size(); ++i) {
    if (node == params[i]) {
      param_index = i;
      break;
    }
  }
  return param_index;
}

void MarkInplaceTensorFlag(const AnfNodePtr &inplace_tensor, const FuncGraphManagerPtr &mgr, RefKeyPtr ref_key);

void MarkInplaceTensorForArg(const FuncGraphPtr &func, int64_t index, RefKeyPtr ref_key) {
  std::vector<CNodePtr> callers = func->GetCallers();
  auto manager = func->manager();
  for (auto caller : callers) {
    auto out_input = caller->input(index + 1);
    auto out_input_abs = out_input->abstract();
    MS_EXCEPTION_IF_NULL(out_input_abs);
    MarkInplaceTensorFlag(out_input, manager, ref_key);
  }
}

RefKeyPtr GetRefKeyFromInputAddress(const AnfNodePtr &input_tensor) {
  std::stringstream ss;
  ss << input_tensor;
  std::string ref_key_str = ss.str();
  auto ref_key = std::make_shared<RefKey>(ref_key_str);
  return ref_key;
}

void MarkInplaceTensorFlag(const AnfNodePtr &inplace_tensor, const FuncGraphManagerPtr &mgr, RefKeyPtr ref_key) {
  auto abs = inplace_tensor->abstract();
  MS_EXCEPTION_IF_NULL(abs);
  // The tensor which has is_parameter or is_inplace_tensor flag,
  // mean need insert Load for operation which has not side effect.
  if (abs->isa<abstract::AbstractRefTensor>()) {
    auto ref_abs = abs->cast<abstract::AbstractRefPtr>();
    if (ref_abs->is_parameter() || ref_abs->is_inplace_tensor()) {
      return;
    }
  }

  // 1) Update the abstract of inplace_tensor
  if (ref_key == nullptr) {
    ref_key = GetRefKeyFromInputAddress(inplace_tensor);
  }
  auto abs_tensor = abs->cast<abstract::AbstractTensorPtr>();
  MS_EXCEPTION_IF_NULL(abs_tensor);
  auto ref_abs = std::make_shared<abstract::AbstractRefTensor>(abs_tensor, ref_key);
  // mark is_inplace_tensor flag.
  ref_abs->set_is_inplace_tensor(true);
  inplace_tensor->set_abstract(ref_abs);

  // 2) parent graph: call need_update_func
  if (inplace_tensor->isa<Parameter>()) {
    // the parameter may be free variable
    FuncGraphPtr need_update_func = inplace_tensor->func_graph();
    int64_t param_index = GetParamIndex(need_update_func, inplace_tensor);
    if (param_index == -1) {
      MS_LOG(INTERNAL_EXCEPTION) << "The parameter is not the arg of the func_graph. The parameter is "
                                 << inplace_tensor->DebugString() << ", func_graph is " << need_update_func->ToString();
    }
    MarkInplaceTensorForArg(need_update_func, param_index, ref_key);
  }

  // 3) the other user of inplace_tensor in the current graph, call node
  auto users = mgr->node_users()[inplace_tensor];
  for (auto &user_iter : users) {
    CNodePtr user = user_iter.first->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(user);
    int index = user_iter.second;
    FuncGraphPtr func_user = GetFuncGraph(user);
    if (func_user != nullptr) {
      auto params = func_user->parameters();
      MarkInplaceTensorFlag(params[index - 1], mgr, ref_key);
      MarkInplaceTensorForArg(func_user, index - 1, ref_key);
    }
  }
}

AnfNodePtr GetInplaceTensors(const CNodePtr &cnode) {
  auto prim_node = cnode->input(0);
  auto prim = GetValueNode<PrimitivePtr>(prim_node);
  std::vector<int64_t> inplace_indexes = GetValue<std::vector<int64_t>>(prim->GetAttr(GRAPH_FLAG_INPLACE_TENSOR));
  std::vector<AnfNodePtr> tensor_nodes;
  for (size_t index = 0; index < inplace_indexes.size(); ++index) {
    if (inplace_indexes[index] == 1) {
      // InplaceOps(inplace_tensor, tensor, u)
      auto real_input = cnode->input(index + 1);
      (void)tensor_nodes.emplace_back(real_input);
    }
  }
  if (tensor_nodes.size() != 1) {
    MS_LOG(INTERNAL_EXCEPTION) << "The Inplace operator has only one input modified by the Inplace operator generally, "
                               << "but the obtained " << tensor_nodes.size();
  }
  return tensor_nodes[0];
}

bool IsInplaceOps(const CNodePtr &cnode) {
  auto prim_node = cnode->input(0);
  auto prim = GetValueNode<PrimitivePtr>(prim_node);
  if (prim != nullptr) {
    return prim->HasAttr(GRAPH_FLAG_INPLACE_TENSOR);
  }
  return false;
}

void UpdateAbstractHasNoInplace(const FuncGraphPtr &root_graph) {
  MS_EXCEPTION_IF_NULL(root_graph);
  auto manager = root_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  const auto &nodes = manager->all_nodes();
  for (auto real_input : nodes) {
    auto abs = real_input->abstract();
    if (abs == nullptr || !abs->isa<abstract::AbstractRefTensor>()) {
      continue;
    }
    auto ref_abs = abs->cast<abstract::AbstractRefPtr>();
    if (ref_abs->is_parameter() || ref_abs->is_inplace_tensor()) {
      continue;
    }

    // 1) Update abstract
    // op1 = InplaceOps(inplace_tensor, tensor1, u)
    // l1 = load(inplace_tensor, u)
    // op2 = No-InplaceOps(l1, tensor2)
    // need update the abstract of tensor from AbstractRefTensor to AbstractTensor
    auto new_abs_tensor = ref_abs->CloneAsTensor();
    real_input->set_abstract(new_abs_tensor);

    // 2) Eliminate load
    // load1 = Load(inplace_tensor, u1)
    // load2 = Load(tensor, u1)              --- need eliminate load
    // no_inplace_node = Sub(load1, load2)
    // make_tuple = MakeTuple(load1, load2) or u2 = UpdateState(u1, load2)
    // u2 = UpdateState(u1, make_tuple)
    auto tensor_users = manager->node_users()[real_input];
    constexpr size_t tensor_index = 1;
    constexpr size_t monad_index = 2;
    constexpr size_t attach_index = 2;
    for (auto &tensor_user_iter : tensor_users) {
      if (!IsPrimitiveCNode(tensor_user_iter.first, prim::kPrimLoad)) {
        continue;
      }
      auto load_node = tensor_user_iter.first->cast<CNodePtr>();
      auto tensor = load_node->input(tensor_index);
      auto monad = load_node->input(monad_index);
      auto monad_users = manager->node_users()[monad];
      for (auto &monad_user_iter : monad_users) {
        if (!IsPrimitiveCNode(monad_user_iter.first, prim::kPrimUpdateState)) {
          continue;
        }
        auto update_state = monad_user_iter.first->cast<CNodePtr>();
        auto attach_node = update_state->input(attach_index)->cast<CNodePtr>();
        if (attach_node == load_node) {
          manager->Replace(update_state, monad);
          manager->Replace(load_node, tensor);
          continue;
        }
        if (IsPrimitiveCNode(attach_node, prim::kPrimMakeTuple)) {
          auto attach_inputs = attach_node->inputs();
          std::vector<AnfNodePtr> new_inputs;
          for (size_t index = 0; index < attach_inputs.size(); ++index) {
            if (attach_inputs[index] != load_node) {
              (void)new_inputs.emplace_back(attach_inputs[index]);
            }
          }
          auto func = attach_node->func_graph();
          auto new_make_tuple = func->NewCNode(new_inputs);
          // new_make_tuple only has one input
          constexpr size_t make_tuple_size = 2;
          if (new_inputs.size() == make_tuple_size) {
            manager->Replace(attach_node, new_inputs[1]);
          } else {
            manager->Replace(attach_node, new_make_tuple);
          }
          manager->Replace(load_node, tensor);
        }
      }
    }
  }
}

// tensor-ref phase.
// All abstracts of tensors and parameters are considered AbstractRefTensor,
// while parameter's abstract is labeled is_parameter.
// So we need to identify tensors that has been modified by inplace,
// and do not eliminate its Lold and UpdateState operators.
bool TensorRef(const FuncGraphPtr &root_graph) {
  MS_EXCEPTION_IF_NULL(root_graph);
  auto manager = root_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  const auto &nodes = manager->all_nodes();
  for (auto node : nodes) {
    auto abs = node->abstract();
    if (!node->isa<CNode>()) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    if (IsInplaceOps(cnode)) {
      auto inplace_tensor = GetInplaceTensors(cnode);
      MarkInplaceTensorFlag(inplace_tensor, manager, nullptr);
    }
  }

  // Update the AbstractRefTensor which without the is_inplace_tensor tag and is_parameter tag to AbstractTensor,
  // Eliminate the load nodes which the abstract of first input has no tag(is_inplace_tensor and is_parameter)
  UpdateAbstractHasNoInplace(root_graph);
  return true;
}
}  // namespace pipeline
}  // namespace mindspore
