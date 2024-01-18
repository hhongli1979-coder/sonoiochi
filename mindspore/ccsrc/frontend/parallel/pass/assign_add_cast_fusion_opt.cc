/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "frontend/parallel/pass/assign_add_cast_fusion_opt.h"

#include <memory>
#include <vector>
#include <list>
#include <utility>
#include <unordered_map>
#include <algorithm>

#include "mindspore/core/ops/framework_ops.h"

#include "mindspore/core/ops/array_ops.h"
#include "mindspore/core/ops/math_ops.h"
#include "mindspore/core/ops/sequence_ops.h"
#include "mindspore/core/ops/nn_optimizer_ops.h"

#include "frontend/parallel/ops_info/ops_utils.h"
#include "frontend/parallel/device_manager.h"
#include "frontend/parallel/pass/pass_utils.h"

namespace mindspore {
namespace parallel {

void RemoveCastOpt(const FuncGraphPtr &graph) {
  if (parallel::g_device_manager == nullptr) {
    MS_LOG(INFO) << "parallel::g_device_manager is not initialized.";
    return;
  }
  auto manager = graph->manager();
  for (const auto &each_graph : manager->func_graphs()) {
    std::list<CNodePtr> graph_orders = each_graph->GetOrderedCnodes();
    std::vector<CNodePtr> origin_nodes_topological(graph_orders.cbegin(), graph_orders.cend());
    for (const auto &node : origin_nodes_topological) {
      if (!IsPrimitiveCNode(node, prim::kPrimAssignAdd)) {
        continue;
      }
      if (!IsPrimitiveCNode(node->cast<CNodePtr>()->input(2), prim::kPrimCast)) {
        continue;
      }
      auto cast_node = node->cast<CNodePtr>()->input(2)->cast<CNodePtr>();
      MS_LOG(ERROR) << "===ylh debug assign_add:" << node->fullname_with_scope()
                    << " cast:" << cast_node->fullname_with_scope();

      std::vector<AnfNodePtr> assign_add_cast{NewValueNode(prim::kPrimAssignAdd), node->input(1), cast_node->input(1)};
      auto assign_add_cnode = each_graph->NewCNode(assign_add_cast);
      manager->Replace(node, assign_add_cnode);
    }
  }
}
}  // namespace parallel
}  // namespace mindspore
