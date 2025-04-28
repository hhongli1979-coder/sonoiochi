/**
 * Copyright 2020-2025 Huawei Technologies Co., Ltd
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

#include "frontend/optimizer/irpass/call_graph_tuple_transform.h"

#include <algorithm>
#include <memory>
#include <vector>

#include "utils/hash_map.h"
#include "mindspore/ops/op_def/framework_ops.h"
#include "utils/hash_set.h"
#include "ir/func_graph.h"
#include "ir/func_graph_cloner.h"
#include "frontend/optimizer/optimizer_caller.h"
#include "frontend/optimizer/anf_visitor.h"
#include "frontend/operator/ops.h"
#include "frontend/optimizer/irpass.h"
#include "frontend/optimizer/optimizer.h"
#include "frontend/optimizer/graph_transform.h"

namespace mindspore {
namespace opt {
namespace irpass {
bool IsFuncGraphCallNode(const AnfNodePtr &node) {
  if (!node->isa<CNode>()) {
    return false;
  }
  auto cnode = node->cast<CNodePtr>();
  return !IsValueNode<Primitive>(cnode->input(kAnfPrimitiveIndex));
}

bool FlattenArgs(const FuncGraphPtr &fg, const AnfNodePtrList &args, size_t start_idx, AnfNodePtrList *new_args) {
  bool change = false;
  for (size_t i = start_idx; i < args.size(); i++) {
    const auto &arg = args[i];
    auto abs = arg->abstract();
    if (abs == nullptr) {
      MS_LOG_WITH_NODE(INTERNAL_EXCEPTION, arg) << "Null abs of arg:" << arg->DebugString();
    }
    // Dynamic length sequence input can not be flattened.
    if (!IsSequenceExpandable(arg->abstract())) {
      new_args->push_back(arg);
      continue;
    }
    auto new_arg = TransformSequenceArgument(fg, arg, abs->cast<abstract::AbstractSequencePtr>());
    (void)new_args->insert(new_args->cend(), new_arg.cbegin(), new_arg.cend());
    change = true;
  }
  return change;
}

AnfNodePtr GraphSequenceTransform::operator()(const OptimizerPtr &optimizer, const AnfNodePtr &node) {
  if (!IsValueNode<FuncGraph>(node)) {
    return nullptr;
  }
  auto fg = GetValueNode<FuncGraphPtr>(node);
  if (fg->has_flag(FUNC_GRAPH_FLAG_ROLLED_HEADER)) {
    return nullptr;
  }
  if (!FuncGraphHasConstantSequenceInput(fg)) {
    return nullptr;
  }
  fg = graph_transform_(fg, optimizer->manager());
  // Can't set abstract of the value node, otherwise the renormalize process won't be executed.
  return NewValueNode(fg);
}

AnfNodePtr PartialSequenceArgTransform::operator()(const OptimizerPtr &optimizer, const AnfNodePtr &node) {
  if (!IsPrimitiveCNode(node, prim::kPrimPartial)) {
    return nullptr;
  }
  auto partial = node->cast<CNodePtr>();
  const auto &partial_inputs = partial->inputs();
  if (IsValueNode<FuncGraph>(partial_inputs[1]) &&
      GetValueNode<FuncGraphPtr>(partial_inputs[1])->has_flag(FUNC_GRAPH_FLAG_ROLLED_HEADER)) {
    return nullptr;
  }
  const auto &fg = partial->func_graph();
  constexpr auto kPartialFirstArgIndex = 2;
  // Put ValueNode<kPrimPartial> and ValueNode<FuncGraph> into new_inputs.
  auto new_inputs = AnfNodePtrList(partial_inputs.begin(), partial_inputs.begin() + kPartialFirstArgIndex);
  auto change = FlattenArgs(fg, partial_inputs, kPartialFirstArgIndex, &new_inputs);
  if (change) {
    auto new_partial = fg->NewCNode(new_inputs);
    new_partial->set_abstract(partial->abstract());
    return new_partial;
  }
  return nullptr;
}

AnfNodePtr CallSequenceArgTransform::operator()(const OptimizerPtr &optimizer, const AnfNodePtr &node) {
  if (!IsFuncGraphCallNode(node)) {
    return nullptr;
  }

  auto call_node = node->cast<CNodePtr>();
  const auto &call_inputs = call_node->inputs();
  if (IsValueNode<FuncGraph>(call_inputs[0]) &&
      GetValueNode<FuncGraphPtr>(call_inputs[0])->has_flag(FUNC_GRAPH_FLAG_ROLLED_HEADER)) {
    return nullptr;
  }
  const auto &fg = call_node->func_graph();
  MS_EXCEPTION_IF_NULL(fg);
  // Put ValueNode<FuncGraph> into inputs.
  auto new_inputs = AnfNodePtrList(call_inputs.begin(), call_inputs.begin() + 1);
  auto change = FlattenArgs(fg, call_inputs, 1, &new_inputs);
  if (change) {
    auto new_call = fg->NewCNode(new_inputs);
    new_call->set_abstract(call_node->abstract());
    return new_call;
  }
  return nullptr;
}

CallGraphSequenceTransform::CallGraphSequenceTransform() {
  (void)transformers_.emplace_back(std::make_shared<GraphSequenceTransform>());
  (void)transformers_.emplace_back(std::make_shared<PartialSequenceArgTransform>());
  (void)transformers_.emplace_back(std::make_shared<CallSequenceArgTransform>());
}

AnfNodePtr CallGraphSequenceTransform::operator()(const OptimizerPtr &optimizer, const AnfNodePtr &node) {
  if (AlreadyHasSparseComponent(node)) {
    return nullptr;
  }
  for (auto &transform : transformers_) {
    auto new_node = (*transform)(optimizer, node);
    if (new_node != nullptr) {
      return new_node;
    }
  }
  return nullptr;
}

bool CallGraphSequenceTransform::AlreadyHasSparseComponent(const AnfNodePtr &node) {
  if (has_sparse_tensor_) {
    return true;
  }
  if (IsFuncGraphCallNode(node) || IsPrimitiveCNode(node, prim::kPrimPartial)) {
    auto call_node = node->cast<CNodePtr>();
    const auto &call_inputs = call_node->inputs();
    for (auto input_node : call_inputs) {
      auto abs = input_node->abstract();
      // If SparseTensor, Tuple(SparseTensor,...) or Tuple(...,(..., SparseTensor)), return false and skip this pass.
      if (abs != nullptr && ContainSparseTensor(abs)) {
        has_sparse_tensor_ = true;
        return true;
      }
    }
  } else if (IsValueNode<FuncGraph>(node)) {
    auto fg = GetValueNode<FuncGraphPtr>(node);
    if (std::any_of(fg->parameters().cbegin(), fg->parameters().cend(), ParamContainSparseTensor)) {
      has_sparse_tensor_ = true;
      return true;
    }
  }
  return false;
}
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
