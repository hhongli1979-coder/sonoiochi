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

#include "frontend/parallel/pass/replace_add2.h"
#include <memory>
#include <vector>
#include <list>
#include <utility>
#include <algorithm>
#include <string>
#include "mindspore/core/ops/array_ops.h"
#include "mindspore/core/ops/math_ops.h"
#include "mindspore/core/ops/sequence_ops.h"
#include "mindspore/core/ops/nn_optimizer_ops.h"
#include "frontend/parallel/ops_info/ops_utils.h"
#include "frontend/parallel/device_manager.h"
#include "frontend/parallel/pass/pass_utils.h"
#include "frontend/parallel/step_parallel_utils.h"

namespace mindspore {
namespace parallel {
namespace {
constexpr size_t kTwoInputs = 3;
constexpr size_t kMakeSeqInputIndex = 1;
constexpr size_t kPrimFuncIndex = 0;

CNodePtr CreateAdd(const FuncGraphPtr &func_graph, const std::vector<AnfNodePtr> &addn_inputs,
                   const std::string &cnode_name) {
  MS_EXCEPTION_IF_NULL(func_graph);
  std::vector<AnfNodePtr> add_inputs(addn_inputs);
  add_inputs[kPrimFuncIndex] = NewValueNode(std::make_shared<Primitive>(kAddOpName));
  auto add = NewCNode(add_inputs, func_graph);
  MS_EXCEPTION_IF_NULL(add);
  add->set_fullname_with_scope(cnode_name);
  return add;
}

}  // namespace

void ReplaceAddn(const FuncGraphPtr &graph) {
  if (parallel::g_device_manager == nullptr) {
    MS_LOG(INFO) << "parallel::g_device_manager is not initialized.";
    return;
  }
  auto manager = graph->manager();
  for (const auto &each_graph : manager->func_graphs()) {
    std::list<CNodePtr> graph_orders = each_graph->GetOrderedCnodes();
    std::vector<CNodePtr> origin_nodes_topological(graph_orders.cbegin(), graph_orders.cend());
    for (const auto &node : origin_nodes_topological) {
      if (!IsPrimitiveCNode(node, prim::kPrimAddN)) {
        continue;
      }
      auto addn_cnode = node->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(addn_cnode);
      const AnfNodePtr make_seq_node = addn_cnode->input(kMakeSeqInputIndex);
      if (IsMakeSequence(make_seq_node)) {
        std::vector<AnfNodePtr> node_inputs = make_seq_node->cast<CNodePtr>()->inputs();
        if (node_inputs.size() != kTwoInputs) {
          continue;
        }
        auto add_cnode = CreateAdd(each_graph, node_inputs, "add2_replaced");
        add_cnode->set_abstract(addn_cnode->abstract());
        manager->Replace(addn_cnode, add_cnode);
      }
    }
  }
}
}  // namespace parallel
}  // namespace mindspore
