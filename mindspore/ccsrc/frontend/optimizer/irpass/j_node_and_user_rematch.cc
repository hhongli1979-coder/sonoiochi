/**
 * Copyright 2024-2025 Huawei Technologies Co., Ltd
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

#include "frontend/optimizer/irpass/j_node_and_user_rematch.h"

#include "ir/core_ops_primitive.h"
#include "frontend/optimizer/optimizer.h"
#include "frontend/optimizer/anf_visitor.h"

namespace mindspore {
namespace opt {
namespace irpass {
AnfNodePtr JNodeAndUserRematch::operator()(const OptimizerPtr &optimizer, const AnfNodePtr &node) {
  auto cnode = dyn_cast<CNode>(node);
  if (cnode == nullptr || cnode->empty()) {
    return nullptr;
  }
  auto input0 = node->cast<CNodePtr>()->input(0);
  if (!IsPrimitiveCNode(input0, prim::kPrimJ)) {
    return nullptr;
  }
  auto j_cnode = input0->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(j_cnode);
  auto manager = optimizer->manager();
  MS_EXCEPTION_IF_NULL(manager);
  const auto &users = manager->node_users()[j_cnode];
  if (users.size() <= 1) {
    return nullptr;
  }

  auto fg = node->func_graph();
  MS_EXCEPTION_IF_NULL(fg);
  auto new_j_cnode = fg->NewCNodeInOrder(j_cnode->inputs());
  new_j_cnode->CloneCNodeInfo(j_cnode);
  auto inputs = cnode->inputs();
  inputs[0] = new_j_cnode;
  return fg->NewCNodeInOrder(inputs);
}
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
