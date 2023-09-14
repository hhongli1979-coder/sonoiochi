/**
 * Copyright 2020-2023 Huawei Technologies Co., Ltd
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

#include "frontend/optimizer/recompute.h"
#include <list>
#include <vector>
#include <tuple>
#include "frontend/optimizer/auto_recompute.h"
#include "ir/func_graph.h"
#include "utils/ms_context.h"
#include "include/common/utils/utils.h"
#include "include/common/utils/recompute_helper.h"
#include "include/common/debug/anf_ir_dump.h"

namespace mindspore {
namespace opt {
void AddRecomputeSubGraphForBpNodes(const std::vector<CNodePtr> &origin_nodes_topological) {
  std::vector<CNodePtr> candicate_bp_cnodes;
  mindspore::HashMap<int32_t, std::vector<CNodePtr>> recomputed_block_node_in_orders;
  for (const auto &cnode : origin_nodes_topological) {
    if (cnode->HasAttr(kAttrDuplicated)) {
      continue;
    }

    if (!cnode->HasPrimalAttr(kPrimalAttrForwardUniqueId)) {
      if (!cnode->HasAttr(kAttrRecomputeSubGraph)) {
        continue;
      }
      auto recompute_block_id = GetValue<size_t>(cnode->GetAttr(kAttrRecomputeSubGraph));
      if (recomputed_block_node_in_orders.find(recompute_block_id) == recomputed_block_node_in_orders.end()) {
        recomputed_block_node_in_orders[recompute_block_id] = {cnode};
      } else {
        recomputed_block_node_in_orders[recompute_block_id].push_back(cnode);
      }
    } else {
      candicate_bp_cnodes.push_back(cnode);
    }
  }

  for (const auto &recomputed_pair : recomputed_block_node_in_orders) {
    auto recomputed_sub_graph_id = recomputed_pair.first;
    auto recomputed_sub_graph = recomputed_pair.second;
    for (const auto &recomputed_cnode : recomputed_sub_graph) {
      if (!recomputed_cnode->HasPrimalAttr(kPrimalAttrUniqueId)) {
        continue;
      }
      for (const auto &candi_node : candicate_bp_cnodes) {
        if (!candi_node->HasPrimalAttr(kPrimalAttrForwardUniqueId)) {
          continue;
        }
        if (GetValue<std::string>(candi_node->GetPrimalAttr(kPrimalAttrForwardUniqueId)) !=
            GetValue<std::string>(recomputed_cnode->GetPrimalAttr(kPrimalAttrUniqueId))) {
          continue;
        }
        candi_node->AddAttr(kAttrRecomputeSubGraph, MakeValue<size_t>(recomputed_sub_graph_id));
      }
    }
  }
}

void InsertRecomputedNodes(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  DumpIR("before_recompute.ir", graph, true);
  if (MsContext::GetInstance()->get_param<bool>(MS_CTX_ENABLE_AUTO_RECOMPUTE)) {
    MS_LOG(ERROR) << "Auto Recompute Starts." << std::endl;
    opt::AutoRecompute recompute;
    recompute.Run(graph);
    MS_LOG(ERROR) << "Auto Recompute Ends." << std::endl;
    DumpIR("during_recompute_after_plan.ir", graph, true);
  }
  auto mng = graph->manager();
  MS_EXCEPTION_IF_NULL(mng);
  {
    std::list<CNodePtr> orders = graph->GetOrderedCnodes();
    std::vector<CNodePtr> origin_nodes_topological(orders.cbegin(), orders.cend());
    SetRecomputedAttr(graph, origin_nodes_topological);
    std::vector<CNodePtr> candidate_recomputed_nodes = FindCandidateRecomputedNodes(mng, origin_nodes_topological);
    mindspore::HashSet<CNodePtr> visited_nodes;
    mindspore::HashMap <CNodePtr, CNodePtr > origin_to_new_checkpoints;
    for (const auto &candidate_recomputed_node : candidate_recomputed_nodes) {
      if (visited_nodes.find(candidate_recomputed_node) != visited_nodes.end()) {
        continue;
      }
      mindspore::HashSet<CNodePtr> max_recomputed_sub_graph = {candidate_recomputed_node};
      // Get max continuous recomputed sub-graph.
      GetMaxSubGraph(mng, &max_recomputed_sub_graph, true, true);
      visited_nodes.insert(max_recomputed_sub_graph.cbegin(), max_recomputed_sub_graph.cend());
      // Get the origin recomputed nodes which directly output to the grad nodes.
      mindspore::HashSet<CNodePtr> origin_recomputed_nodes;
      mindspore::HashSet<CNodePtr> target_nodes;
      mindspore::HashSet<CNodePtr> checkpoints_sub_graph;
      GetOriginRecomputeAndTargetNodes(mng, max_recomputed_sub_graph, &origin_recomputed_nodes, &target_nodes);
      // Also get the inputs of origin recomputed nodes which eventually output to the grad nodes.
      GetMaxSubGraph(mng, &origin_recomputed_nodes, true, false);
      GetCheckpoints(mng, origin_recomputed_nodes, &checkpoints_sub_graph);
      CreateNewCheckpoints(graph, origin_recomputed_nodes, target_nodes,
                          checkpoints_sub_graph, &origin_to_new_checkpoints);
    }
    std::vector < std::tuple<CNodePtr, int, CNodePtr> > replace_edges;
    for(const auto &[checkpoint, new_checkpoint] : origin_to_new_checkpoints) {
      MS_LOG(ERROR) << "CheckPoints Map : " << checkpoint->fullname_with_scope()
                    << " ---> " << new_checkpoint->fullname_with_scope();
      MS_EXCEPTION_IF_NULL(checkpoint);
      MS_EXCEPTION_IF_NULL(new_checkpoint);
      const auto &node_users = mng->node_users();
      auto output_set_iter = node_users.find(checkpoint);
      if (output_set_iter == node_users.end()) {
        continue;
      }
      for (const auto &node_index_set : output_set_iter->second) {
        auto output_node = node_index_set.first;
        auto node_index = node_index_set.second;
        MS_EXCEPTION_IF_NULL(output_node);
        replace_edges.emplace_back(output_node->cast<CNodePtr>(), node_index, new_checkpoint);
      }
    }
    for(auto [output_node, node_index, new_checkpoint] : replace_edges) {
      mng->SetEdge(output_node, node_index, new_checkpoint);
    }
  }
  DumpIR("during_recompute_create_checkpoints.ir", graph, true);
  {
    std::list<CNodePtr> orders = graph->GetOrderedCnodes();
    std::vector<CNodePtr> origin_nodes_topological(orders.cbegin(), orders.cend());
    SetRecomputedAttr(graph, origin_nodes_topological);
    // Get candidate origin recomputed nodes which have no grad inputs and output to at least one grad node directly.
    std::vector<CNodePtr> candidate_recomputed_nodes = FindCandidateRecomputedNodes(mng, origin_nodes_topological);
    mindspore::HashSet<CNodePtr> visited_nodes;
    size_t recompute_sub_graph_id = 0;
    for (const auto &candidate_recomputed_node : candidate_recomputed_nodes) {
      if (visited_nodes.find(candidate_recomputed_node) != visited_nodes.end()) {
        continue;
      }
      mindspore::HashSet<CNodePtr> max_recomputed_sub_graph = {candidate_recomputed_node};
      // Get max continuous recomputed sub-graph.
      GetMaxSubGraph(mng, &max_recomputed_sub_graph, true, true);
      visited_nodes.insert(max_recomputed_sub_graph.cbegin(), max_recomputed_sub_graph.cend());
      for (const auto &sub_graph_node : max_recomputed_sub_graph) {
        sub_graph_node->AddAttr(kAttrRecomputeSubGraph, MakeValue(recompute_sub_graph_id));
      }
      recompute_sub_graph_id++;
      // Get the origin recomputed nodes which directly output to the grad nodes.
      mindspore::HashSet<CNodePtr> origin_recomputed_nodes;
      mindspore::HashSet<CNodePtr> target_nodes;
      GetOriginRecomputeAndTargetNodes(mng, max_recomputed_sub_graph, &origin_recomputed_nodes, &target_nodes);
      // Also get the inputs of origin recomputed nodes which eventually output to the grad nodes.
      GetMaxSubGraph(mng, &origin_recomputed_nodes, true, false);

      // Get the inputs of the first target node in the topological sequence. The duplicated recomputed nodes should
      // not be executed until these inputs are ready.
      std::vector<AnfNodePtr> first_target_inputs =
        GetFirstTargetInputs(origin_nodes_topological, max_recomputed_sub_graph, origin_recomputed_nodes, target_nodes);
      mindspore::HashMap<CNodePtr, CNodePtr> origin_to_recomputed_nodes;
      mindspore::HashMap<CNodePtr, CNodePtr> origin_to_new_target_nodes;
      // Begin duplicate origin recomputed nodes with each target node.
      DuplicateRecomputedNodes(graph, target_nodes, origin_recomputed_nodes, first_target_inputs,
                              &origin_to_new_target_nodes, &origin_to_recomputed_nodes);
      // Update the topological nodes.
      for (size_t i = 0; i < origin_nodes_topological.size(); ++i) {
        auto iter = origin_to_new_target_nodes.find(origin_nodes_topological[i]);
        if (iter != origin_to_new_target_nodes.end()) {
          origin_nodes_topological[i] = iter->second;
        }
      }
    }
    // Set need cse attr for doing cse after recompute.
    for (const auto &node : orders) {
      if (WithRecomputedScope(node)) {
        node->AddAttr(kAttrNeedCseAfterRecompute, MakeValue(true));
      }
    }
    std::list<CNodePtr> new_orders = graph->GetOrderedCnodes();
    std::vector<CNodePtr> new_origin_nodes_topological(new_orders.cbegin(), new_orders.cend());
    AddRecomputeSubGraphForBpNodes(new_origin_nodes_topological);
  }
  DumpIR("after_recompute.ir", graph, true);
}
}  // namespace opt
}  // namespace mindspore
