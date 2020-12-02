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

#include "frontend/optimizer/recompute.h"
#include <memory>
#include <queue>
#include <utility>
#include <list>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include "ir/func_graph.h"
#include "mindspore/core/base/core_ops.h"

namespace mindspore {
namespace opt {
namespace {
constexpr auto kGradientsFlag = "Gradients";
constexpr auto kAttrRecomputed = "recomputed";
bool IsTargetNode(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  if (!node->isa<CNode>()) {
    return false;
  }
  return node->fullname_with_scope().find(kGradientsFlag) == 0;
}

bool WithRecomputedScope(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  if (!node->isa<CNode>()) {
    return false;
  }
  return node->fullname_with_scope().find(kAttrRecomputed) == 0;
}

bool IsSetRecomputed(const AnfNodePtr &node) {
  auto prim = GetCNodePrimitive(node);
  if (prim != nullptr) {
    auto recompute_val = prim->GetAttr(kAttrRecomputed);
    if (recompute_val != nullptr && recompute_val->isa<BoolImm>()) {
      return GetValue<bool>(recompute_val);
    }
  }
  return false;
}

bool IsCandidateRecomputedNode(const CNodePtr &node) { return !IsTargetNode(node) && IsSetRecomputed(node); }

std::vector<CNodePtr> FindCandidateRecomputedNodes(const FuncGraphManagerPtr &mng,
                                                   const std::vector<CNodePtr> &cnodes) {
  MS_EXCEPTION_IF_NULL(mng);
  std::vector<CNodePtr> candidate_recomputed_nodes;
  for (const auto &cnode : cnodes) {
    if (!IsCandidateRecomputedNode(cnode)) {
      continue;
    }
    // Check outputs.
    const auto &node_users = mng->node_users();
    auto output_set_iter = node_users.find(cnode);
    if (output_set_iter == node_users.end()) {
      continue;
    }
    const auto &node_index_set = output_set_iter->second;
    if (!std::any_of(node_index_set.begin(), node_index_set.end(),
                     [](const std::pair<AnfNodePtr, int> &node_index) { return IsTargetNode(node_index.first); })) {
      continue;
    }
    // Check inputs.
    const auto &inputs = cnode->inputs();
    if (std::any_of(inputs.begin(), inputs.end(), [](const AnfNodePtr &node) { return IsTargetNode(node); })) {
      continue;
    }
    candidate_recomputed_nodes.emplace_back(cnode);
  }
  return candidate_recomputed_nodes;
}

void GetMaxSubGraph(const FuncGraphManagerPtr &mng, std::unordered_set<CNodePtr> *recomputed_nodes, bool get_inputs,
                    bool get_outputs) {
  MS_EXCEPTION_IF_NULL(mng);
  MS_EXCEPTION_IF_NULL(recomputed_nodes);
  std::queue<CNodePtr> nodes_to_visit;
  for (const auto &node : *recomputed_nodes) {
    nodes_to_visit.push(node);
  }
  recomputed_nodes->clear();
  while (!nodes_to_visit.empty()) {
    auto current_node = nodes_to_visit.front();
    nodes_to_visit.pop();
    recomputed_nodes->insert(current_node);
    if (get_inputs) {
      for (const auto &input : current_node->inputs()) {
        if (input->isa<CNode>()) {
          auto input_cnode = input->cast<CNodePtr>();
          if (recomputed_nodes->find(input_cnode) == recomputed_nodes->end() &&
              IsCandidateRecomputedNode(input_cnode)) {
            nodes_to_visit.push(input_cnode);
          }
        }
      }
    }

    if (get_outputs) {
      const auto &node_users = mng->node_users();
      auto output_set_iter = node_users.find(current_node);
      if (output_set_iter == node_users.end()) {
        continue;
      }
      for (const auto &node_index_set : output_set_iter->second) {
        auto output_node = node_index_set.first;
        if (output_node->isa<CNode>()) {
          auto output_cnode = output_node->cast<CNodePtr>();
          if (recomputed_nodes->find(output_cnode) == recomputed_nodes->end() &&
              IsCandidateRecomputedNode(output_cnode)) {
            nodes_to_visit.push(output_cnode);
          }
        }
      }
    }
  }
}

void GetOriginRecomputeAndTargetNodes(const FuncGraphManagerPtr &mng,
                                      const std::unordered_set<CNodePtr> &max_recomputed_sub_graph,
                                      std::unordered_set<CNodePtr> *recompute_nodes,
                                      std::unordered_set<CNodePtr> *target_nodes) {
  MS_EXCEPTION_IF_NULL(mng);
  const auto &node_users = mng->node_users();
  for (const auto &node : max_recomputed_sub_graph) {
    bool inserted = false;
    auto output_set_iter = node_users.find(node);
    if (output_set_iter == node_users.end()) {
      continue;
    }
    for (const auto &node_index_set : output_set_iter->second) {
      auto output_node = node_index_set.first;
      if (!IsTargetNode(output_node)) {
        continue;
      }
      target_nodes->insert(output_node->cast<CNodePtr>());
      if (!inserted) {
        recompute_nodes->insert(node);
        inserted = true;
      }
    }
  }
}

std::vector<AnfNodePtr> GetFirstTargetInputs(const std::vector<CNodePtr> &origin_nodes_topological,
                                             const std::unordered_set<CNodePtr> &recomputed_origin_nodes,
                                             const std::unordered_set<CNodePtr> &target_nodes) {
  std::vector<AnfNodePtr> first_target_inputs;
  for (const auto &node : origin_nodes_topological) {
    if (target_nodes.find(node) != target_nodes.end()) {
      for (size_t i = 1; i < node->size(); ++i) {
        auto input = node->input(i);
        if (input->isa<CNode>() &&
            recomputed_origin_nodes.find(input->cast<CNodePtr>()) != recomputed_origin_nodes.end()) {
          continue;
        }
        first_target_inputs.emplace_back(input);
      }
      break;
    }
  }
  return first_target_inputs;
}

CNodePtr NewRecomputedNode(const FuncGraphPtr &graph, const CNodePtr &origin_node,
                           const std::vector<AnfNodePtr> &first_target_inputs,
                           const std::unordered_set<CNodePtr> &recomputed_origin_nodes,
                           std::unordered_map<CNodePtr, CNodePtr> *origin_to_recomputed_nodes) {
  MS_EXCEPTION_IF_NULL(origin_to_recomputed_nodes);
  auto iter = origin_to_recomputed_nodes->find(origin_node);
  if (iter != origin_to_recomputed_nodes->end()) {
    return iter->second;
  }
  MS_LOG(DEBUG) << "Begin to Duplicating origin recomputed node: " << origin_node->DebugString();
  MS_EXCEPTION_IF_NULL(origin_node);
  auto prim = GetCNodePrimitive(origin_node);
  MS_EXCEPTION_IF_NULL(prim);
  auto new_prim = std::make_shared<Primitive>(prim->name());
  new_prim->SetAttrs(prim->attrs());
  new_prim->set_prim_type(prim->prim_type());
  std::vector<AnfNodePtr> new_inputs{NewValueNode(new_prim)};
  bool has_recomputed_inputs = false;
  for (size_t i = 1; i < origin_node->size(); ++i) {
    auto input = origin_node->input(i);
    MS_EXCEPTION_IF_NULL(input);
    if (!input->isa<CNode>()) {
      new_inputs.emplace_back(input);
      continue;
    }
    auto input_cnode = input->cast<CNodePtr>();
    if (recomputed_origin_nodes.find(input_cnode) == recomputed_origin_nodes.end()) {
      new_inputs.emplace_back(input);
    } else {
      has_recomputed_inputs = true;
      new_inputs.emplace_back(NewRecomputedNode(graph, input_cnode, first_target_inputs, recomputed_origin_nodes,
                                                origin_to_recomputed_nodes));
    }
  }
  // Add the execution dependency.
  if (!has_recomputed_inputs && new_inputs.size() > 1) {
    std::vector<AnfNodePtr> make_tuple_inputs{NewValueNode(prim::kPrimMakeTuple)};
    std::copy(first_target_inputs.begin(), first_target_inputs.end(), std::back_inserter(make_tuple_inputs));
    auto first_input = new_inputs[1];
    MS_EXCEPTION_IF_NULL(first_input);
    std::vector<AnfNodePtr> depend_inputs{NewValueNode(prim::kPrimDepend), first_input,
                                          graph->NewCNode(make_tuple_inputs)};
    auto depend_node = graph->NewCNode(depend_inputs);
    MS_EXCEPTION_IF_NULL(depend_node);
    depend_node->set_abstract(first_input->abstract());
    new_inputs[1] = depend_node;
  }
  auto recomputed_node = graph->NewCNode(new_inputs);
  recomputed_node->set_abstract(origin_node->abstract());
  recomputed_node->set_scope(origin_node->scope());
  origin_to_recomputed_nodes->insert(std::make_pair(origin_node, recomputed_node));
  return recomputed_node;
}

void SetRecomputedAttr(const FuncGraphPtr &graph, const std::vector<CNodePtr> &origin_nodes_topological) {
  MS_EXCEPTION_IF_NULL(graph);
  auto mng = graph->manager();
  MS_EXCEPTION_IF_NULL(mng);
  for (const auto &node : origin_nodes_topological) {
    if (!WithRecomputedScope(node)) {
      continue;
    }
    auto prim = GetCNodePrimitive(node);
    if (prim == nullptr) {
      continue;
    }
    auto new_prim = std::make_shared<Primitive>(prim->name());
    new_prim->SetAttrs(prim->attrs());
    new_prim->set_prim_type(prim->prim_type());
    new_prim->set_attr(kAttrRecomputed, MakeValue(true));
    std::vector<AnfNodePtr> new_inputs{NewValueNode(new_prim)};
    const auto &origin_inputs = node->inputs();
    std::copy(origin_inputs.begin() + 1, origin_inputs.end(), std::back_inserter(new_inputs));
    auto new_node = graph->NewCNode(new_inputs);
    new_node->set_abstract(node->abstract());
    new_node->set_scope(node->scope());
    mng->Replace(node, new_node);

    const auto &node_users = mng->node_users();
    auto output_set_iter = node_users.find(new_node);
    if (output_set_iter == node_users.end()) {
      continue;
    }
    std::vector<AnfNodePtr> tuple_getitem_output_nodes;
    for (const auto &node_index_set : output_set_iter->second) {
      auto output_node = node_index_set.first;
      auto output_prim = GetCNodePrimitive(output_node);
      if (output_prim != nullptr && output_prim->name() == prim::kPrimTupleGetItem->name()) {
        tuple_getitem_output_nodes.emplace_back(output_node);
      }
    }
    for (const auto &output_node : tuple_getitem_output_nodes) {
      auto new_output_prim = std::make_shared<Primitive>(prim::kPrimTupleGetItem->name());
      new_output_prim->set_attr(kAttrRecomputed, MakeValue(true));
      std::vector<AnfNodePtr> new_tuple_getitem_inputs{NewValueNode(new_output_prim)};
      auto origin_tuple_getitem_inputs = output_node->cast<CNodePtr>()->inputs();
      std::copy(origin_tuple_getitem_inputs.begin(), origin_tuple_getitem_inputs.end(),
                std::back_inserter(new_tuple_getitem_inputs));
      auto new_tuple_getitem = graph->NewCNode(new_tuple_getitem_inputs);
      new_tuple_getitem->set_abstract(output_node->abstract());
      mng->Replace(output_node, new_tuple_getitem);
    }
  }
}
}  // namespace

void InsertRecomputedNodes(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  auto mng = graph->manager();
  MS_EXCEPTION_IF_NULL(mng);
  std::list<CNodePtr> old_orders = graph->GetOrderedCnodes();
  std::vector<CNodePtr> old_nodes_topological(old_orders.begin(), old_orders.end());
  SetRecomputedAttr(graph, old_nodes_topological);
  std::list<CNodePtr> new_orders = graph->GetOrderedCnodes();
  std::vector<CNodePtr> origin_nodes_topological(new_orders.begin(), new_orders.end());
  // Get candidate origin recomputed nodes which have no grad inputs and output to at least one grad node directly.
  std::vector<CNodePtr> candidate_recomputed_nodes = FindCandidateRecomputedNodes(mng, origin_nodes_topological);
  std::unordered_set<CNodePtr> visited_nodes;
  for (const auto &candidate_recomputed_node : candidate_recomputed_nodes) {
    if (visited_nodes.find(candidate_recomputed_node) != visited_nodes.end()) {
      continue;
    }
    std::unordered_set<CNodePtr> max_recomputed_sub_graph = {candidate_recomputed_node};
    // Get max continuous recomputed sub-graph.
    GetMaxSubGraph(mng, &max_recomputed_sub_graph, true, true);
    visited_nodes.insert(max_recomputed_sub_graph.begin(), max_recomputed_sub_graph.end());
    // Get the origin recomputed nodes which directly output to the grad nodes.
    std::unordered_set<CNodePtr> origin_recomputed_nodes;
    std::unordered_set<CNodePtr> target_nodes;
    GetOriginRecomputeAndTargetNodes(mng, max_recomputed_sub_graph, &origin_recomputed_nodes, &target_nodes);
    // Also get the inputs of origin recomputed nodes which eventually output to the grad nodes.
    GetMaxSubGraph(mng, &origin_recomputed_nodes, true, false);

    // Get the inputs of the first target node in the topological sequence. The duplicated recomputed nodes should
    // not be executed until these inputs are ready.
    std::vector<AnfNodePtr> first_target_inputs =
      GetFirstTargetInputs(origin_nodes_topological, origin_recomputed_nodes, target_nodes);
    std::unordered_map<CNodePtr, CNodePtr> origin_to_recomputed_nodes;
    // Begin duplicate origin recomputed nodes with each target node.
    for (const auto &target_node : target_nodes) {
      MS_EXCEPTION_IF_NULL(target_node);
      MS_LOG(DEBUG) << "Rebuild a new target_node " << target_node->DebugString() << " with the new recomputed input";
      auto target_cnode = target_node->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(target_cnode);
      std::vector<AnfNodePtr> new_target_inputs;
      for (const auto &input : target_cnode->inputs()) {
        MS_EXCEPTION_IF_NULL(input);
        if (!input->isa<CNode>()) {
          new_target_inputs.emplace_back(input);
        } else {
          auto input_cnode = input->cast<CNodePtr>();
          if (origin_recomputed_nodes.find(input_cnode) != origin_recomputed_nodes.end()) {
            new_target_inputs.emplace_back(NewRecomputedNode(graph, input_cnode, first_target_inputs,
                                                             origin_recomputed_nodes, &origin_to_recomputed_nodes));
          } else {
            new_target_inputs.emplace_back(input_cnode);
          }
        }
      }
      auto new_target_node = graph->NewCNode(new_target_inputs);
      new_target_node->set_abstract(target_node->abstract());
      new_target_node->set_scope(target_node->scope());
      mng->Replace(target_node, new_target_node);
    }
  }
}
}  // namespace opt
}  // namespace mindspore
