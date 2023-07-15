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

#include "plugin/device/ascend/optimizer/ge/hcom/add_depend_for_reduce_scatter.h"
#include <map>
#include <vector>
#include <utility>
#include "mindspore/core/ops/sequence_ops.h"
#include "mindspore/core/ops/framework_ops.h"
#include "include/common/utils/utils.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "include/common/utils/parallel_context.h"

namespace mindspore {
namespace opt {
AnfNodePtr GetNextUser(const FuncGraphPtr &graph, const AnfNodePtr &input, const std::vector<AnfNodePtr> &all_nodes) {
  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  auto &node_users = manager->node_users();
  auto iter = node_users.find(input);
  if (iter == node_users.end()) {
    MS_LOG(INTERNAL_EXCEPTION) << "node has no output in manager." << trace::DumpSourceLines(input);
  }
  std::map<AnfNodePtr, size_t> node_index_map;
  for (size_t i = 0; i < all_nodes.size(); i++) {
    node_index_map.insert(std::pair<AnfNodePtr, int64_t>(all_nodes[i], i));
  }
  auto user_items = iter->second;
  auto min_index = all_nodes.size();
  for (const auto &node_pair : user_items) {
    auto node = node_pair.first;
    MS_EXCEPTION_IF_NULL(node);
    if (IsPrimitiveCNode(node, prim::kPrimMakeTuple)) {
      continue;
    }
    if (node_index_map.find(node) == node_index_map.end()) {
      MS_LOG(EXCEPTION) << "Can not find node in node_index_map, node: " << node->fullname_with_scope();
    }
    if (min_index > node_index_map[node]) {
      min_index = node_index_map[node];
    }
  }

  if (min_index == all_nodes.size()) {
    MS_LOG(INFO) << "Node has no successor node, node: " << input->fullname_with_scope();
    return nullptr;
  }

  auto succ_node = all_nodes[min_index];
  MS_LOG(DEBUG) << "Input node: " << input->fullname_with_scope()
                << ", successor node: " << succ_node->fullname_with_scope();
  return succ_node;
}

std::vector<AnfNodePtr> GetAllNodesInputs(const std::vector<AnfNodePtr> &all_nodes) {
  if (all_nodes.empty()) {
    MS_LOG(EXCEPTION) << "There are no reduce_scatter nodes, please check the graph.";
  }
  std::vector<AnfNodePtr> input_nodes;
  for (auto &node : all_nodes) {
    MS_EXCEPTION_IF_NULL(node);
    auto input_node = common::AnfAlgo::GetInputNode(node->cast<CNodePtr>(), 0);
    input_nodes.push_back(input_node);
  }
  return input_nodes;
}

bool AddDependForReduceScatter::Run(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  bool changed = false;
  const auto &node_list = TopoSort(graph->get_return());
  std::map<int64_t, std::vector<AnfNodePtr>> reduce_scatter_nodes;
  std::map<int64_t, AnfNodePtr> fusion_last_reduce_scatter_nodes;

  for (auto &node : node_list) {
    MS_EXCEPTION_IF_NULL(node);
    if (!node->cast<CNodePtr>() || !AnfUtils::IsRealKernel(node)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    bool is_recompute = cnode->GetAttr(kAttrDuplicated) != nullptr && GetValue<bool>(cnode->GetAttr(kAttrDuplicated));
    if (common::AnfAlgo::GetCNodeName(cnode) == kReduceScatterOpName &&
        common::AnfAlgo::HasNodeAttr(kAttrFusion, cnode) &&
        common::AnfAlgo::GetNodeAttr<int64_t>(cnode, kAttrFusion) > 0 && !is_recompute) {
      reduce_scatter_nodes[common::AnfAlgo::GetNodeAttr<int64_t>(cnode, kAttrFusion)].push_back(node);
      fusion_last_reduce_scatter_nodes[common::AnfAlgo::GetNodeAttr<int64_t>(cnode, kAttrFusion)] = node;
    }
  }

  auto next_nodes_iter = reduce_scatter_nodes.begin();
  auto fusion_last_nodes_iter = fusion_last_reduce_scatter_nodes.begin();
  auto fusion_size = SizeToInt(reduce_scatter_nodes.size());
  for (int64_t i = 0; i < fusion_size - 1; i++) {
    auto next_fusion_nodes = (++next_nodes_iter)->second;
    auto fusion_last_node = (fusion_last_nodes_iter++)->second;
    MS_EXCEPTION_IF_NULL(fusion_last_node);
    auto last_node_succ = GetNextUser(graph, fusion_last_node, node_list);
    if (last_node_succ == nullptr) {
      MS_LOG(DEBUG) << "ReduceScatter has no successor nodes.";
      continue;
    }
    auto next_fusion_nodes_inputs = GetAllNodesInputs(next_fusion_nodes);
    for (auto &next_input_node : next_fusion_nodes_inputs) {
      MS_EXCEPTION_IF_NULL(next_input_node);
      auto next_input_cnode = next_input_node->cast<CNodePtr>();
      std::vector<AnfNodePtr> inputs = {NewValueNode(std::make_shared<Primitive>(prim::kPrimDepend->name())),
                                        common::AnfAlgo::GetInputNode(next_input_cnode, 0), last_node_succ};
      MS_LOG(DEBUG) << "Add Depend between node: " << last_node_succ->fullname_with_scope()
                    << " and node: " << next_input_node->fullname_with_scope();
      auto new_input = graph->NewCNode(inputs);
      new_input->set_abstract(common::AnfAlgo::GetInputNode(next_input_cnode, 0)->abstract());
      common::AnfAlgo::SetNodeInput(next_input_cnode, new_input, 0);
    }
    changed = true;
  }
  return changed;
}
}  // namespace opt
}  // namespace mindspore
