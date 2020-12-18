/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "frontend/optimizer/irpass/updatestate_eliminate.h"

namespace mindspore::opt::irpass {
namespace {
// data = Depend(input, attach)
// monad = UpdateState(input, attach)
constexpr size_t kInputIndex = 1;
constexpr size_t kAttachIndex = 2;

FuncGraphManagerPtr GetManager(const AnfNodePtr &node) {
  auto fg = node->func_graph();
  if (fg == nullptr) {
    return nullptr;
  }
  return fg->manager();
}

// Return true if the partial_node is only used by the given update_state node.
bool OnlyUpdatestateUse(const CNodePtr &update_state_node, const AnfNodePtr &partial_node) {
  auto mgr = GetManager(update_state_node);
  if (mgr == nullptr) {
    return false;
  }
  auto &node_users = mgr->node_users();
  auto iter = node_users.find(partial_node);
  if (iter == node_users.end()) {
    return false;
  }
  auto &partial_users = iter->second;
  return (partial_users.size() == 1) && (partial_users.front().first == update_state_node);
}

// {prim::kPrimUpdateState, monad, partial} -> monad
// If the partial only be UpdateState's input, the partial should be eliminate in inline pass without Auto_monad.
// so need eliminate the updatestate. (the updatestate should be replaced by its input monad)
AnfNodePtr EliminateUpdateStateWithPartial(const CNodePtr &update_state_node, const CNodePtr &partial_node) {
  if (OnlyUpdatestateUse(update_state_node, partial_node)) {
    return update_state_node->input(kInputIndex);
  }
  return nullptr;
}

// Eliminate redundant UpdateState/Depend pair nodes caused by inline.
// Convert:
//    x1 = Depend(x, u)
//    u1 = UpdateState(u, x1)
//    out = x_user(x1)
//    u2 = u_user(u1)
// To:
//    out = x_user(x)
//    u2 = u_user(u)
AnfNodePtr EliminateUpdateStateWithDepend(const CNodePtr &update_state, const CNodePtr &depend) {
  auto input_monad = depend->inputs().at(kAttachIndex);
  if (!HasAbstractMonad(input_monad)) {
    // Skip if Depend attach input is not a monad.
    return nullptr;
  }
  auto update_monad = update_state->inputs().at(kInputIndex);
  if (!HasAbstractMonad(update_monad)) {
    // Skip if UpdateState input is not a monad.
    MS_LOG(WARNING) << "Not a monad input: " << update_state->DebugString();
    return nullptr;
  }
  // Check monad inputs.
  const auto &input_monad_abs = *(input_monad->abstract());
  const auto &update_monad_abs = *(update_monad->abstract());
  bool same_monad = (input_monad_abs == update_monad_abs);
  if (!same_monad) {
    // Skip if they are different monad (one is IO, another is U).
    return nullptr;
  }
  // Now we can eliminate the UpdateState and Depend nodes.
  auto mgr = GetManager(update_state);
  if (mgr == nullptr) {
    return nullptr;
  }
  // Replace Depend with its input.
  auto depend_input = depend->inputs().at(kInputIndex);
  mgr->Replace(depend, depend_input);
  // Replace UpdateState node with the input monad of Depend.
  return input_monad;
}

// Eliminate useless make_tuple with 'Dead Node'.
// Convert:
//   t = make_tuple(input, "Dead Node")
//   u = UpdateState(u, t)
// To:
//   u = UpdateState(u, input)
AnfNodePtr EliminateUpdateStateWithMakeTuple(const CNodePtr &update_state, const CNodePtr &make_tuple) {
  constexpr size_t kMakeTupleSize = 3;
  if (make_tuple->size() != kMakeTupleSize) {
    return nullptr;
  }
  auto &node = make_tuple->inputs().at(kAttachIndex);
  auto node_abs = node->abstract();
  if (node_abs == nullptr || !node_abs->isa<abstract::AbstractError>()) {
    return nullptr;
  }
  auto fg = update_state->func_graph();
  if (fg == nullptr) {
    return nullptr;
  }
  // Create a new UpdateState to replace the old one.
  const auto &attch = make_tuple->inputs().at(kInputIndex);
  auto new_update_state = fg->NewCNode({update_state->input(0), update_state->input(1), attch});
  new_update_state->set_abstract(update_state->abstract());
  new_update_state->set_scope(update_state->scope());
  return new_update_state;
}
}  // namespace

AnfNodePtr UpdatestateEliminater::operator()(const OptimizerPtr &, const AnfNodePtr &node) {
  auto update_state_node = dyn_cast<CNode>(node);
  if (update_state_node == nullptr || update_state_node->inputs().empty()) {
    MS_LOG(WARNING) << "UpdatestateEliminater encounter invalid node: " << node->DebugString();
    return nullptr;
  }
  auto &attach = update_state_node->inputs().at(kAttachIndex);
  if (IsPrimitiveCNode(attach, prim::kPrimDepend)) {
    return EliminateUpdateStateWithDepend(update_state_node, attach->cast<CNodePtr>());
  }
  if (IsPrimitiveCNode(attach, prim::kPrimPartial)) {
    return EliminateUpdateStateWithPartial(update_state_node, attach->cast<CNodePtr>());
  }
  if (IsPrimitiveCNode(attach, prim::kPrimMakeTuple)) {
    return EliminateUpdateStateWithMakeTuple(update_state_node, attach->cast<CNodePtr>());
  }
  return nullptr;
}

}  // namespace mindspore::opt::irpass
