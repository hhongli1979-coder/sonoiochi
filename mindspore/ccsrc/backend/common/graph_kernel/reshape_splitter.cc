/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
#include "backend/common/graph_kernel/reshape_splitter.h"

#include <vector>
#include <queue>

#include "backend/common/graph_kernel/core/split_schemer.h"
#include "ir/graph_utils.h"
#include "ir/manager.h"
#include "include/common/utils/anfalgo.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_r.h"

namespace mindspore::graphkernel {

class ReshapeSplitSchemer : public CommonSplitSchemer {
 public:
  ReshapeSplitSchemer() = default;
  ~ReshapeSplitSchemer() = default;
  bool Split(const FuncGraphPtr &func_graph) override;

 private:
  void FindNodeAncestors(const AnfNodePtr &node, HashSet<AnfNodePtr> &ancestors_set, HashSet<AnfNodePtr> &nodes_set);
  bool CheckUsesAncestorsTransitively(AnfNodePtr node, const HashSet<AnfNodePtr> &reshape_ancestors_set,
                                      HashSet<AnfNodePtr> &checked);
  void FindReshapeDescendants(FuncGraphManagerPtr manager, const AnfNodePtr &reshape_op,
                              const HashSet<AnfNodePtr> &reshape_ancestors_set,
                              HashSet<AnfNodePtr> &reshape_valid_descendants_set,
                              HashSet<AnfNodePtr> &invalid_descendants_set, const HashSet<AnfNodePtr> &nodes_set);
  void ProcessGroupRecursively(FuncGraphManagerPtr manager, HashSet<AnfNodePtr> &group,
                               std::vector<HashSet<AnfNodePtr>> &final_groups);
  std::vector<HashSet<AnfNodePtr>> Process(const FuncGraphPtr &func_graph);

  std::vector<AnfNodePtr> toposorted_cnodes_;
};

bool ReshapeSplitSchemer::CheckUsesAncestorsTransitively(AnfNodePtr node,
                                                         const HashSet<AnfNodePtr> &reshape_ancestors_set,
                                                         HashSet<AnfNodePtr> &checked) {
  if (checked.find(node) != checked.end()) {
    return false;
  }
  checked.insert(node);

  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  for (const auto &input : cnode->inputs()) {
    if (!input->isa<CNode>()) {
      continue;
    }

    // Direct check: if input is an ancestor
    if (reshape_ancestors_set.find(input) != reshape_ancestors_set.end()) {
      return true;
    }

    // Transitive check: if input transitively uses ancestors
    if (CheckUsesAncestorsTransitively(input, reshape_ancestors_set, checked)) {
      return true;
    }
  }
  return false;
}

void ReshapeSplitSchemer::FindReshapeDescendants(FuncGraphManagerPtr manager, const AnfNodePtr &reshape_node,
                                                 const HashSet<AnfNodePtr> &reshape_ancestors_set,
                                                 HashSet<AnfNodePtr> &reshape_valid_descendants_set,
                                                 HashSet<AnfNodePtr> &invalid_descendants_set,
                                                 const HashSet<AnfNodePtr> &nodes_set) {
  std::queue<CNodePtr> bfs_queue;
  HashSet<AnfNodePtr> visited;
  const auto &reshape_cnode = reshape_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(reshape_cnode);
  bfs_queue.push(reshape_cnode);
  visited.insert(reshape_cnode);

  while (!bfs_queue.empty()) {
    AnfNodePtr current = bfs_queue.front();
    bfs_queue.pop();

    for (const auto &user_with_idx : manager->node_users()[current]) {
      const auto &user = user_with_idx.first;
      if (!user->isa<CNode>()) {
        continue;
      }
      if (nodes_set.find(user) == nodes_set.end()) {
        continue;
      }
      if (visited.find(user) != visited.end()) {
        continue;
      }
      visited.insert(user);

      HashSet<AnfNodePtr> checked;
      bool uses_ancestors = CheckUsesAncestorsTransitively(user, reshape_ancestors_set, checked);

      if (uses_ancestors) {
        invalid_descendants_set.insert(user);
      } else {
        reshape_valid_descendants_set.insert(user);
      }

      bfs_queue.push(user->cast<CNodePtr>());
    }
  }
}

void ReshapeSplitSchemer::FindNodeAncestors(const AnfNodePtr &node, HashSet<AnfNodePtr> &ancestors_set,
                                            HashSet<AnfNodePtr> &nodes_set) {
  std::function<void(const AnfNodePtr &)> find_ancestors = [&find_ancestors, &ancestors_set,
                                                            &nodes_set](const AnfNodePtr &node) {
    auto cnode = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    for (const auto &input : cnode->inputs()) {
      if (!input->isa<CNode>()) {
        continue;
      }
      if (nodes_set.find(input) == nodes_set.end()) {
        continue;
      }
      ancestors_set.insert(input);
      find_ancestors(input);
    }
  };
  find_ancestors(node);
}

// Process group2 recursively to handle multiple reshapes
void ReshapeSplitSchemer::ProcessGroupRecursively(FuncGraphManagerPtr manager, HashSet<AnfNodePtr> &group,
                                                  std::vector<HashSet<AnfNodePtr>> &final_groups) {
  if (group.empty()) {
    return;
  }

  std::vector<AnfNodePtr> topo_sorted_group;
  AnfNodePtr reshape_node{nullptr};
  topo_sorted_group.reserve(group.size());
  for (const auto &node : group) {
    if (reshape_node == nullptr && GetCNodePrimitive(node)->name() == prim::kPrimReshape->name()) {
      reshape_node = node;
    }
    if (group.find(node) != group.end()) {
      topo_sorted_group.push_back(node);
    }
  }

  if (reshape_node == nullptr) {
    if (!group.empty()) {
      final_groups.push_back(group);
    }
    return;
  }

  HashSet<AnfNodePtr> reshape_ancestors_set;
  FindNodeAncestors(reshape_node, reshape_ancestors_set, group);

  HashSet<AnfNodePtr> valid_descendants_set;
  HashSet<AnfNodePtr> invalid_descendants_set;
  FindReshapeDescendants(manager, reshape_node, reshape_ancestors_set, valid_descendants_set, invalid_descendants_set,
                         group);
  // Create new subgroup for this reshape
  HashSet<AnfNodePtr> reshape_subgroup;
  reshape_subgroup.insert(reshape_node);
  for (const auto &node : reshape_ancestors_set) {
    reshape_subgroup.insert(node);
  }
  for (const auto &node : valid_descendants_set) {
    reshape_subgroup.insert(node);
  }

  // Add this subgroup to final groups
  final_groups.push_back(reshape_subgroup);

  for (const auto &node : reshape_subgroup) {
    group.erase(node);
  }

  // Recursively process the remaining group2
  ProcessGroupRecursively(manager, group, final_groups);
}

std::vector<HashSet<AnfNodePtr>> ReshapeSplitSchemer::Process(const FuncGraphPtr &func_graph) {
  // Step 1: Find the first reshape
  AnfNodePtr reshape_node{nullptr};
  for (auto cnode : toposorted_cnodes_) {
    if (GetCNodePrimitive(cnode)->name() == prim::kPrimReshape->name()) {
      reshape_node = cnode;
      break;
    }
  }
  MS_EXCEPTION_IF_NULL(reshape_node);
  // Step 2: Find all ancestors of the reshape
  HashSet<AnfNodePtr> reshape_ancestors_set;
  HashSet<AnfNodePtr> cnodes_set;
  for (auto cnode : toposorted_cnodes_) {
    cnodes_set.insert(cnode);
  }
  FindNodeAncestors(reshape_node, reshape_ancestors_set, cnodes_set);
  // Step 3: Find valid descendants using BFS
  auto manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  HashSet<AnfNodePtr> valid_descendants_set;
  HashSet<AnfNodePtr> invalid_descendants_set;
  FindReshapeDescendants(manager, reshape_node, reshape_ancestors_set, valid_descendants_set, invalid_descendants_set,
                         cnodes_set);
  // Step 4: Create initial groups
  HashSet<AnfNodePtr> group1, group2;
  // Add reshape and its ancestors to group1
  group1.insert(reshape_node);
  for (const auto &ancestor : reshape_ancestors_set) {
    group1.insert(ancestor);
  }
  for (const auto &valid_desc : valid_descendants_set) {
    group1.insert(valid_desc);
  }
  
  // Add remaining nodes (including invalid descendants) to group2
  for (const auto &op : toposorted_cnodes_) {
    if (group1.find(op) == group1.end()) {
      group2.insert(op);
    }
  }
  // Step 5: Process group2 recursively to handle multiple reshapes
  std::vector<HashSet<AnfNodePtr>> final_groups;
  final_groups.push_back(group1);  // group1 is already processed correctly
  ProcessGroupRecursively(manager, group2, final_groups);
  return final_groups;
}

bool ReshapeSplitSchemer::Split(const FuncGraphPtr &func_graph) {
  split_plan_.clear();
  need_inline_.clear();
  node_group_.clear();
  toposorted_cnodes_ = TopoSort(func_graph->output(), SuccIncoming, [](const AnfNodePtr &anf_node) {
    return anf_node->isa<CNode>() ? IncludeType::FOLLOW : IncludeType::EXCLUDE;
  });
  std::vector<HashSet<AnfNodePtr>> final_groups = Process(func_graph);
  for (size_t i = 0; i < final_groups.size(); i++) {
    for (auto node : final_groups[i]) {
      node_group_[node] = i;
    }
    need_inline_.push_back(0);
  }
  
  split_plan_.resize(final_groups.size());
  for (auto node : toposorted_cnodes_) {
    MS_EXCEPTION_IF_CHECK_FAIL(node_group_.find(node) != node_group_.end(), "find node " + node->ToString() + " failed");
    auto group_id = node_group_[node];
    split_plan_[group_id].push_back(node);
  }
  MS_LOG(DEBUG) << Dump();
  GroupReturnNode(func_graph);
  return true;
}

SplitSchemerPtr ReshapeSplitter::GetSplitSchema(const std::string &processor) {
  (void)processor;
  return std::make_shared<ReshapeSplitSchemer>();
}

bool ReshapeSplitter::Run(const FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(func_graph);
  auto mng = func_graph->manager();
  MS_EXCEPTION_IF_NULL(mng);
  auto nodes = TopoSort(func_graph->get_return());
  bool changed{false};
  for (auto node : nodes) {
    if (!common::AnfAlgo::IsGraphKernel(node)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    auto sub_graph = common::AnfAlgo::GetCNodeFuncGraphPtr(cnode);
    MS_EXCEPTION_IF_NULL(sub_graph);
    auto sub_graph_nodes = TopoSort(sub_graph->get_return());
    // Step 1: Check if the subgraph needs to be split
    if (!std::any_of(sub_graph_nodes.begin(), sub_graph_nodes.end(), [](const AnfNodePtr n) {
          return n->isa<CNode>() && GetCNodePrimitive(n)->name() == prim::kPrimReshape->name();
        })) {
      continue;
    }
    // Step 2: Split the nodes in the target subgraph into multiple groups
    changed = TrySplit(cnode) || changed;
  }
  if (changed) {
    SetKernelInfo(func_graph);
  }
  mng->RemoveRoots();
  mng->KeepRoots({func_graph});
  return changed;
}
}  // namespace mindspore::graphkernel
