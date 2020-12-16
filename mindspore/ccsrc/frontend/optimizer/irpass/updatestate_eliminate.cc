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
bool OnlyUpdatestateUse(const CNodePtr &update_state_node, const AnfNodePtr &partial_node) {
  auto fg = update_state_node->func_graph();
  auto mng = fg->manager();
  auto &node_users = mng->node_users();
  auto iter = node_users.find(partial_node);
  if (iter == node_users.end()) {
    return false;
  }
  auto &partial_users = iter->second;
  return (partial_users.size() == 1) && (partial_users.front().first == update_state_node);
}

// {prim::kPrimUpdateState, monad, partial} -> monad
// if the partial only be UpdateState's input, the partial should be eliminate in inline pass without Auto_monad.
// so need eliminate the updatestate. (the updatestate should be replaced by monad)
AnfNodePtr EliminateUpdateStateWithPartial(const CNodePtr &update_state_node) {
  constexpr auto kFirstDataInputIndex = 1;
  constexpr auto kSecondDataInputIndex = 2;
  auto partial_node = update_state_node->input(kSecondDataInputIndex);
  if (IsPrimitiveCNode(partial_node, prim::kPrimPartial) && OnlyUpdatestateUse(update_state_node, partial_node)) {
    return update_state_node->input(kFirstDataInputIndex);
  }
  return nullptr;
}

// Eliminate redundant Depend and its related UpdateState nodes.
// Convert:
//   u1 = UpdateState(u, input)
//   x = Depend(x, u1)
//   u2 = UpdateState(u, x)
//   x = Depend(x, u2)       # the input depend_node
// To:
//   u1 = UpdateState(u, input)
//   x = Depend(x, u1)
AnfNodePtr EliminateDependWithUpdateState(const CNodePtr &depend_node) {
  constexpr auto kDataIndex = 1;
  constexpr auto kAttachIndex = 2;
  auto update_state = dyn_cast<CNode>(depend_node->inputs().at(kAttachIndex));
  if (!IsPrimitiveCNode(update_state, prim::kPrimUpdateState)) {
    // Skip if Depend not connected with UpdateState.
    return nullptr;
  }
  auto prev_depend = dyn_cast<CNode>(update_state->inputs().at(kAttachIndex));
  if (prev_depend != depend_node->inputs().at(kDataIndex)) {
    // Skip if two Depend nodes not follow same data input.
    return nullptr;
  }
  if (prev_depend != update_state->inputs().at(kAttachIndex)) {
    // Skip if UpdateState connected with previous Depend node.
    return nullptr;
  }
  if (!IsPrimitiveCNode(prev_depend, prim::kPrimDepend)) {
    // Skip if Depend data input is not a Depend.
    return nullptr;
  }
  auto prev_update_state = dyn_cast<CNode>(prev_depend->inputs().at(kAttachIndex));
  if (!IsPrimitiveCNode(prev_update_state, prim::kPrimUpdateState)) {
    // Skip if previous UpdateState node not found.
    return nullptr;
  }
  auto state_input = update_state->inputs().at(kDataIndex);
  if (state_input != prev_update_state && state_input != prev_update_state->inputs().at(kDataIndex)) {
    // Skip if two UpdateState nodes nether connected by monad, nor use same monad.
    return nullptr;
  }
  // Replace current depend node with previous depend node.
  return prev_depend;
}
}  // namespace

AnfNodePtr UpdatestateEliminater::operator()(const OptimizerPtr &, const AnfNodePtr &node) {
  if (node->func_graph() == nullptr) {
    return nullptr;
  }
  if (IsPrimitiveCNode(node, prim::kPrimUpdateState)) {
    return EliminateUpdateStateWithPartial(node->cast<CNodePtr>());
  }
  if (IsPrimitiveCNode(node, prim::kPrimDepend)) {
    return EliminateDependWithUpdateState(node->cast<CNodePtr>());
  }
  return nullptr;
}

}  // namespace mindspore::opt::irpass
