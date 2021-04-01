/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "pipeline/jit/static_analysis/order_enforce.h"
#include <algorithm>
#include <map>
#include <set>
#include <unordered_set>
#include <queue>
#include "base/core_ops.h"

namespace mindspore::pipeline {
namespace {

class OrderEnforcer {
 public:
  explicit OrderEnforcer(const FuncGraphPtr &func_graph) : func_graph_(func_graph), manager_(func_graph->manager()) {
    MS_EXCEPTION_IF_NULL(func_graph_);
    MS_EXCEPTION_IF_NULL(manager_);
  }
  ~OrderEnforcer() = default;

  void Run() {
    auto nodes = TopoSort(func_graph_->get_return());
    for (auto &node : nodes) {
      if (!IsPrimitiveCNode(node, prim::kPrimUpdateState)) {
        // Skip nodes other than UpdateState.
        nodes_before_update_state_.insert(node);
        continue;
      }
      auto update_state = node->cast<CNodePtr>();
      if (!HasAbstractUMonad(update_state->input(1))) {
        // Skip UpdateStates for IO.
        nodes_before_update_state_.insert(node);
        continue;
      }
      auto &attach = update_state->input(2);
      if (IsPrimitiveCNode(attach, prim::kPrimLoad)) {
        // Handle UpdateState with Load.
        EnforceOrderForLoad(update_state, attach->cast<CNodePtr>());
      } else if (IsPrimitiveCNode(attach, prim::kPrimMakeTuple)) {
        // Handle UpdateState with MakeTuple.
        EnforceOrderForTuple(update_state, attach->cast<CNodePtr>());
      }
    }
  }

 private:
  void EnforceOrderForLoad(const CNodePtr &update_state, const CNodePtr &load) {
    // Find load users, ignore processed nodes.
    auto load_users = FindLoadUsers(load, update_state);
    // Find load users that not depend on the UpdateState,
    // and than let UpdateState depend on them.
    for (auto &load_user : load_users) {
      if (!IsDependOn(load_user, update_state)) {
        processed_nodes_.insert(load_user);
        manager_->AddEdge(update_state, load_user);
      }
    }
  }

  void EnforceOrderForTuple(const CNodePtr &update_state, const CNodePtr &make_tuple) {
    // The UpdateState should be the only one user of the make_tuple.
    // for performance, we only check the number of output edges.
    if (manager_->node_users()[make_tuple].size() != 1) {
      return;
    }
    // Find load users from the tuple of Load nodes.
    std::unordered_set<AnfNodePtr> all_load_users;
    auto &inputs = make_tuple->inputs();
    for (size_t i = 1; i < inputs.size(); ++i) {
      auto &input = inputs.at(i);
      if (!IsPrimitiveCNode(input, prim::kPrimLoad)) {
        continue;
      }
      auto load = input->cast<CNodePtr>();
      auto load_users = FindLoadUsers(load, make_tuple);
      all_load_users.insert(load_users.begin(), load_users.end());
    }
    // Find load users that not depend on the UpdateState,
    // and than let UpdateState depend on them.
    for (auto &load_user : all_load_users) {
      if (!IsDependOn(load_user, update_state)) {
        processed_nodes_.insert(load_user);
        manager_->AddEdge(update_state, load_user);
      }
    }
  }

  // Check if the load user node depend on the given UpdateState node.
  bool IsDependOn(const AnfNodePtr &load_user, const AnfNodePtr &update_state) {
    auto user_cnode = dyn_cast<CNode>(load_user);
    if (user_cnode == nullptr) {
      return false;
    }
    size_t seen = NewSeenGeneration();
    std::queue<CNodePtr> q;
    user_cnode->seen_ = seen;
    q.push(user_cnode);
    while (!q.empty()) {
      auto cnode = q.front();
      q.pop();
      for (auto &input : cnode->inputs()) {
        if (input == update_state) {
          // Dependency found.
          return true;
        }
        if (input->seen_ == seen) {
          // Skip visited nodes.
          continue;
        }
        if (nodes_before_update_state_.find(input) != nodes_before_update_state_.end()) {
          // Skip nodes that placed before the UpdateState node.
          continue;
        }
        if (input->func_graph() != func_graph_) {
          // Skip nodes that not belong to current graph.
          continue;
        }
        auto input_cnode = dyn_cast<CNode>(input);
        if (input_cnode != nullptr) {
          input_cnode->seen_ = seen;
          q.push(input_cnode);
        }
      }
    }
    return false;
  }

  // Find Load users as the candidate nodes to enforce order of execution.
  std::set<AnfNodePtr> FindLoadUsers(const CNodePtr &load, const AnfNodePtr &exclude) {
    auto &node_users = manager_->node_users();
    auto iter = node_users.find(load);
    if (iter == node_users.end()) {
      return {};
    }
    std::set<AnfNodePtr> load_users;
    auto &users = iter->second;
    for (auto &user : users) {
      auto &user_node = user.first;
      if (user_node == exclude) {
        // Skip excluded node.
        continue;
      }
      if (processed_nodes_.find(user_node) != processed_nodes_.end()) {
        // Skip processed nodes.
        continue;
      }
      auto cnode = dyn_cast<CNode>(user_node);
      MS_EXCEPTION_IF_NULL(cnode);
      auto &inputs = cnode->inputs();
      const bool has_u_input =
        std::any_of(inputs.begin() + 1, inputs.end(), [](const AnfNodePtr &input) { return HasAbstractUMonad(input); });
      if (has_u_input) {
        // Skip nodes with memory side effects, which use u input.
        continue;
      }
      load_users.insert(cnode);
    }
    return load_users;
  }

 private:
  const FuncGraphPtr &func_graph_;
  FuncGraphManagerPtr manager_;
  std::unordered_set<AnfNodePtr> nodes_before_update_state_;
  std::unordered_set<AnfNodePtr> processed_nodes_;
};

}  // namespace

//
// Enforce order of execution for Load users node.
//
void OrderEnforce(const FuncGraphPtr &func_graph) {
  OrderEnforcer enforcer(func_graph);
  enforcer.Run();
}
}  // namespace mindspore::pipeline
