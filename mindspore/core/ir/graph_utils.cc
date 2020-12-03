/**
 * This is the C++ adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
 *
 * Copyright 2019-2020 Huawei Technologies Co., Ltd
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

#include "ir/graph_utils.h"

#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <stack>
#include <vector>
#include <tuple>
#include <string>
#include <fstream>
#include <deque>
#include <set>

#include "ir/func_graph.h"
#include "utils/log_adapter.h"
#include "utils/ms_context.h"

namespace mindspore {
std::vector<AnfNodePtr> TopoSort(const AnfNodePtr &root, const SuccFunc &succ, const IncludeFunc &include) {
  std::set<AnfNodePtr> roots = {root};
  return TopoSortAll(roots, succ, include);
}

// Topological sorting with depth-first search algorithm, starts from a set of roots.
// We use node.seen_ as the temporary mark and use node.extra_seen_ as the permanent mark.
std::vector<AnfNodePtr> TopoSortAll(const std::set<AnfNodePtr> &roots, const SuccFunc &succ,
                                    const IncludeFunc &include) {
  std::vector<AnfNodePtr> res;
  if (roots.empty()) {
    return res;
  }
  // Put roots into todo list except null ones.
  std::deque<std::tuple<AnfNodePtr, bool, bool>> todo;
  for (auto &root : roots) {
    if (root != nullptr) {
      todo.emplace_back(root, false, false);
    }
  }
  // Prepare a new mark value.
  size_t seen = NewSeenGeneration();
  // Loop until todo list is empty.
  while (!todo.empty()) {
    // Pop the last one from todo list.
    auto [node, backward, is_include] = todo.back();
    todo.pop_back();
    // Skip if permanent mark is set.
    if (node->extra_seen_ == seen) {
      continue;
    }
    // Handle backward node.
    if (backward) {
      if (node->seen_ != seen) {
        MS_LOG(EXCEPTION) << "Backward with not visited node: " << node->DebugString();
      }
      // Remove temporary mark.
      node->seen_ = 0;
      // Mark with permanent mark.
      node->extra_seen_ = seen;
      // Put node to sorted list if required.
      if (is_include) {
        res.emplace_back(node);
      }
      continue;
    }
    // It is a cycle if temporary mark already set.
    if (node->seen_ == seen) {
      MS_LOG(EXCEPTION) << "Graph exists cycle, node " << node->DebugString(2);
    }
    // Mark with temporary mark.
    node->seen_ = seen;
    // Retrieve include state by calling 'include' function.
    auto state = include(node);
    // Put node back to todo list for backward process.
    todo.emplace_back(node, true, state != EXCLUDE);
    if (state != FOLLOW) {
      // Skip successors if FOLLOW is not required.
      continue;
    }
    // Follow successors.
    auto succs = succ(node);
    for (auto &next : succs) {
      // Cycle check is disabled by set 'next->seen_ != seen' condition,
      // since cycle is allowed in cross graph topological sorting.
      if (next != nullptr && next->seen_ != seen) {
        todo.emplace_back(next, false, false);
      }
    }
  }
  return res;
}

// search the cnodes inside this graph only
std::vector<CNodePtr> BroadFirstSearchGraphCNodes(const std::vector<CNodePtr> &starts) {
  std::deque<CNodePtr> todo(1024);
  todo.clear();
  todo.insert(todo.end(), starts.begin(), starts.end());
  std::vector<CNodePtr> sorted_nodes;
  auto seen = NewSeenGeneration();
  while (!todo.empty()) {
    CNodePtr top = todo.front();
    todo.pop_front();
    sorted_nodes.push_back(top);
    auto inputs = top->inputs();
    for (auto &item : inputs) {
      if (item->seen_ == seen) {
        continue;
      }

      if (item->isa<CNode>()) {
        todo.push_back(item->cast<CNodePtr>());
      }
      item->seen_ = seen;
    }
  }
  return sorted_nodes;
}

std::vector<FuncGraphPtr> BroadFirstSearchGraphUsed(FuncGraphPtr root) {
  std::deque<FuncGraphPtr> todo;
  todo.push_back(root);
  std::vector<FuncGraphPtr> sorted;
  auto seen = NewSeenGeneration();
  while (!todo.empty()) {
    FuncGraphPtr top = todo.front();
    todo.pop_front();
    sorted.push_back(top);
    auto used = top->func_graphs_used();
    for (auto &item : used) {
      if (item.first->seen_ == seen) {
        continue;
      }
      todo.push_back(item.first);
      item.first->seen_ = seen;
    }
  }
  return sorted;
}

// PushSuccessors push cnode inputs to a vector as successors for topo sort.
static void PushSuccessors(const CNodePtr &cnode, std::vector<AnfNodePtr> *vecs) {
  auto &inputs = cnode->inputs();
  vecs->reserve(vecs->size() + inputs.size());
  // To keep evaluate order from left to right, we push inputs in reversed order.
  vecs->insert(vecs->end(), inputs.rbegin(), inputs.rend());
}

std::vector<AnfNodePtr> SuccDeeper(const AnfNodePtr &node) {
  std::vector<AnfNodePtr> vecs;
  if (node == nullptr) {
    return vecs;
  }

  if (IsValueNode<FuncGraph>(node)) {
    auto graph = GetValueNode<FuncGraphPtr>(node);
    auto ret = graph->get_return();
    if (ret != nullptr) {
      vecs.push_back(ret);
    }
    return vecs;
  } else if (node->func_graph() != nullptr) {
    if (node->isa<CNode>()) {
      PushSuccessors(node->cast<CNodePtr>(), &vecs);
    }
    auto graph = node->func_graph();
    if (graph->get_return() != nullptr) {
      vecs.push_back(graph->get_return());
    }
    return vecs;
  }

  return vecs;
}

std::vector<AnfNodePtr> SuccDeeperSimple(const AnfNodePtr &node) {
  std::vector<AnfNodePtr> vecs;
  if (node == nullptr) {
    return vecs;
  }

  if (IsValueNode<FuncGraph>(node)) {
    auto graph = GetValueNode<FuncGraphPtr>(node);
    auto ret = graph->get_return();
    if (ret != nullptr) {
      vecs.push_back(ret);
    }
    return vecs;
  } else {
    if (node->isa<CNode>()) {
      PushSuccessors(node->cast<CNodePtr>(), &vecs);
    }
    return vecs;
  }
}

std::vector<AnfNodePtr> SuccIncoming(const AnfNodePtr &node) {
  std::vector<AnfNodePtr> vecs;
  auto cnode = dyn_cast<CNode>(node);
  if (cnode != nullptr) {
    PushSuccessors(cnode, &vecs);
  }
  return vecs;
}

std::vector<AnfNodePtr> SuccIncludeFV(const FuncGraphPtr &fg, const AnfNodePtr &node) {
  std::vector<AnfNodePtr> vecs;
  if (node == nullptr) {
    return vecs;
  }
  if (node->isa<CNode>()) {
    auto cnode = node->cast<CNodePtr>();
    auto &inputs = cnode->inputs();
    // Check if free variables used.
    for (const auto &input : inputs) {
      auto input_fg = GetValueNode<FuncGraphPtr>(input);
      if (input_fg) {
        for (auto &fv : input_fg->free_variables_nodes()) {
          if (fv->func_graph() == fg && fg->nodes().contains(fv)) {
            vecs.push_back(fv);
          }
        }
      }
    }
    PushSuccessors(cnode, &vecs);
  }
  return vecs;
}

const std::vector<AnfNodePtr> &GetInputs(const AnfNodePtr &node) {
  static std::vector<AnfNodePtr> empty_inputs;
  auto cnode = dyn_cast<CNode>(node);
  if (cnode != nullptr) {
    return cnode->inputs();
  }
  return empty_inputs;
}

IncludeType AlwaysInclude(const AnfNodePtr &) { return FOLLOW; }

IncludeType IncludeBelongGraph(const FuncGraphPtr &fg, const AnfNodePtr &node) {
  if (node->func_graph() == fg) {
    return FOLLOW;
  } else {
    return EXCLUDE;
  }
}

FuncGraphIndex::FuncGraphIndex(const FuncGraphPtr &fg, const SearchFunc &search, const IncludeFunc &include) {
  MS_EXCEPTION_IF_NULL(fg);
  Acquire(fg);

  auto vec = search(fg->get_return(), include);
  for (auto &node : vec) {
    MS_EXCEPTION_IF_NULL(node);
    Acquire(node);
    if (node->func_graph() != nullptr) {
      Acquire(node->func_graph());
    }
  }
}

std::set<FuncGraphPtr> FuncGraphIndex::GetFuncGraphs(const std::string &key) {
  std::set<FuncGraphPtr> func_graphs;
  if (index_func_graph_.find(key) != index_func_graph_.end()) {
    func_graphs = index_func_graph_[key];
  }
  return func_graphs;
}

std::set<AnfNodePtr> FuncGraphIndex::GetNodes(const std::string &key) {
  if (index_node_.find(key) != index_node_.end()) {
    return index_node_[key];
  }

  return std::set<AnfNodePtr>();
}

FuncGraphPtr FuncGraphIndex::GetFirstFuncGraph(const std::string &key) {
  if (GetFuncGraphs(key).empty()) {
    return nullptr;
  }

  auto fg = *GetFuncGraphs(key).begin();
  return fg;
}

AnfNodePtr FuncGraphIndex::GetFirstNode(const std::string &key) {
  if (GetNodes(key).empty()) {
    return nullptr;
  }

  auto node = *GetNodes(key).begin();
  return node;
}

void FuncGraphIndex::Acquire(const FuncGraphPtr &key) {
  std::string name = label_manage::Label(key->debug_info());
  if (!name.empty()) {
    (void)index_func_graph_[name].insert(key);
  }
}

void FuncGraphIndex::Acquire(const AnfNodePtr &key) {
  std::string name = label_manage::Label(key->debug_info());
  if (!name.empty()) {
    (void)index_node_[name].insert(key);
  }
}
}  // namespace mindspore
