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

#include "pipeline/jit/ps/static_analysis/inplace_validation.h"
#include <string>
#include <vector>
#include <utility>
#include "mindspore/ops/op_def/framework_ops.h"
#include "mindspore/core/include/ir/core_ops_primitive.h"
#include "frontend/optimizer/utils.h"

namespace mindspore {
namespace pipeline {
namespace {
bool IsInplaceOps(const AnfNodePtr &node) {
  if (!node->isa<CNode>()) {
    return false;
  }
  auto prim_node = node->cast<CNodePtr>()->input(0);
  auto prim = GetValueNode<PrimitivePtr>(prim_node);
  if (prim != nullptr) {
    return prim->inplace_prim();
  }
  return false;
}

bool CheckRequiresGradRefkeysInInplaceOps(const std::string &ref_key_str,
                                          const std::vector<std::string> &requires_grad_refkeys) {
  auto iter = std::find(requires_grad_refkeys.begin(), requires_grad_refkeys.end(), ref_key_str);
  return iter != requires_grad_refkeys.end();
}

void CheckInplaceOpValidate(const FuncGraphPtr &func_graph, const std::vector<std::string> &requires_grad_refkeys) {
  MS_EXCEPTION_IF_NULL(func_graph);
  const auto &nodes = TopoSort(func_graph->get_return());
  for (size_t i = 0; i < nodes.size(); ++i) {
    auto node = nodes[i];
    MS_EXCEPTION_IF_NULL(node);
    if (!IsInplaceOps(node)) {
      continue;
    }
    auto abs = node->abstract();
    MS_EXCEPTION_IF_NULL(abs);
    if (!abs->isa<abstract::AbstractRefTensor>()) {
      continue;
    }
    auto abs_ref = abs->cast<abstract::AbstractRefPtr>();
    MS_EXCEPTION_IF_NULL(abs_ref->ref_key_value());
    auto ref_key = abs_ref->ref_key_value()->cast<StringImmPtr>();
    MS_EXCEPTION_IF_NULL(ref_key);
    std::string ref_key_str = ref_key->value();
    if (CheckRequiresGradRefkeysInInplaceOps(ref_key_str, requires_grad_refkeys)) {
      MS_LOG(EXCEPTION) << "A leaf Variable that requires grad is being used in an in-place operation.";
    }
  }
}

// %0 = J(@forward_fun)
// %1 = %0(%args0, %args1, ...)
// %2 = TupleGetItem(%1, I64(1))
// %3 = %2(xxx)
// %4 = TupleGetItem(%3, I64(1))  input 0
// %5 = TupleGetItem(%3, I64(2))  input 1
// %6 = TupleGetItem(%3, I64(0))  parameters
// %7 = RefToEmbed(%para3_net.param1)
// ...
// %10 = Load(%param1, u)
// %11 = PrimFunc_ZerosLike(%10)
// %12 = EnvironGet(%6, %7, %11)
std::vector<std::string> GetRequiresGradRefKeys(const AnfNodePtr &j_node, const FuncGraphPtr &forward_func) {
  auto func = j_node->func_graph();
  MS_EXCEPTION_IF_NULL(func);
  auto mgr = func->manager();
  MS_EXCEPTION_IF_NULL(mgr);
  auto j_node_caller = opt::GetBpropCaller(mgr, j_node);                      // %1
  auto j_getter = opt::GetBpropGetter(mgr, j_node_caller->cast<CNodePtr>());  // %2
  auto j_getter_caller = opt::GetBpropCaller(mgr, j_getter);                  // %3
  std::vector<std::string> ref_keys;
  auto arg_inputs = forward_func->parameters();
  constexpr size_t ref_to_embed_index = 2;
  constexpr size_t index_in_tuple_getitem = 2;
  const AnfNodeIndexSet &user_nodes = mgr->node_users()[j_getter_caller];
  for (const auto &iter : user_nodes) {
    if (!IsPrimitiveCNode(iter.first, prim::kPrimTupleGetItem)) {
      continue;
    }
    auto idx = GetValueNode<Int64ImmPtr>(iter.first->cast<CNodePtr>()->input(index_in_tuple_getitem));
    if (idx == nullptr) {
      continue;
    }
    // Process parameters
    if (idx->value() == 0) {
      const AnfNodeIndexSet &grad_param_user_nodes = mgr->node_users()[iter.first];  // %6
      // EnvironGet is a user node
      for (const auto &grad_param_iter : grad_param_user_nodes) {
        if (IsPrimitiveCNode(grad_param_iter.first, prim::kPrimEnvironGet)) {
          auto ref_to_embed = grad_param_iter.first->cast<CNodePtr>()->input(ref_to_embed_index);
          MS_EXCEPTION_IF_NULL(ref_to_embed);
          if (ref_to_embed->isa<CNode>()) {
            MS_EXCEPTION_IF_NULL(ref_to_embed->cast<CNodePtr>()->input(1));
            auto abs = ref_to_embed->cast<CNodePtr>()->input(1)->abstract();
            if (abs == nullptr) {
              continue;
            }
            auto ref_key = abstract::GetRefKeyFromAbstract(abs);
            MS_LOG(DEBUG) << "The ref_key of parameter is: " << ref_key;
            ref_keys.push_back(ref_key);
          }
        }
      }
      continue;
    }
    // %5 or %6
    auto arg_input = arg_inputs[idx->value() - 1];
    MS_EXCEPTION_IF_NULL(arg_input);
    auto arg_input_abs = arg_input->abstract();
    if (arg_input_abs && arg_input_abs->isa<abstract::AbstractRefTensor>()) {
      auto arg_input_ref_key = abstract::GetRefKeyFromAbstract(arg_input_abs);
      MS_LOG(DEBUG) << "The ref_key of arg is: " << arg_input_ref_key;
      ref_keys.push_back(arg_input_ref_key);
    }
  }
  return ref_keys;
}

std::vector<std::pair<FuncGraphPtr, std::vector<std::string>>> GetForwardFuncGraphRefKeys(const FuncGraphPtr &root) {
  MS_EXCEPTION_IF_NULL(root);
  // Record forward func_graph
  std::vector<std::pair<FuncGraphPtr, std::vector<std::string>>> forward_func_refkeys;
  const auto &all_nodes = TopoSort(root->get_return(), SuccDeeperSimple, AlwaysInclude);
  for (const auto &node : all_nodes) {
    if (!IsPrimitiveCNode(node, prim::kPrimJ)) {
      continue;
    }

    auto cnode = node->cast<CNodePtr>();
    auto forward_fg = GetValueNode<FuncGraphPtr>(cnode->input(1));
    if (forward_fg == nullptr) {
      continue;
    }
    auto ref_keys = GetRequiresGradRefKeys(node, forward_fg);
    forward_func_refkeys.push_back(std::make_pair(forward_fg, ref_keys));
  }
  return forward_func_refkeys;
}
}  // namespace

bool InplaceValidation(const FuncGraphPtr &root) {
  MS_EXCEPTION_IF_NULL(root);
  auto forward_func_refkeys = GetForwardFuncGraphRefKeys(root);
  for (auto fg_refkey_pair : forward_func_refkeys) {
    auto forword_func = fg_refkey_pair.first;
    auto ref_keys = fg_refkey_pair.second;
    CheckInplaceOpValidate(forword_func, ref_keys);
  }
  return false;
}
}  // namespace pipeline
}  // namespace mindspore
