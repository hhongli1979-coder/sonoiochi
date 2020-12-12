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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_UPDATESTATE_ELIMINATE_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_UPDATESTATE_ELIMINATE_H_

#include <vector>
#include <algorithm>
#include <memory>

#include "frontend/optimizer/irpass.h"
#include "frontend/optimizer/optimizer.h"
#include "frontend/optimizer/anf_visitor.h"
#include "frontend/operator/ops.h"

namespace mindspore {
namespace opt {
namespace irpass {
// {prim::kPrimUpdateState, monad, partial} -> monad
// if the partial only be UpdateState's input, the partial should be eliminate in inline pass without Auto_monad.
// so need eliminate the updatestate. (the updatestate should be replaced by monad)
class UpdatestateEliminater : public AnfVisitor {
 public:
  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    if (!IsPrimitiveCNode(node, prim::kPrimUpdateState) || node->func_graph() == nullptr) {
      return nullptr;
    }
    constexpr auto kFirstDataInputIndex = 1;
    constexpr auto kSecondDataInputIndex = 2;
    auto update_state_node = node->cast<CNodePtr>();
    auto partial_node = update_state_node->input(kSecondDataInputIndex);
    if (IsPrimitiveCNode(partial_node, prim::kPrimPartial) && OnlyUpdatestateUse(update_state_node, partial_node)) {
      return update_state_node->input(kFirstDataInputIndex);
    }
    return nullptr;
  }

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
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_UPDATESTATE_ELIMINATE_H_
