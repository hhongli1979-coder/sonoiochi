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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_PARAMETER_ELIMINATE_H
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_PARAMETER_ELIMINATE_H
#include <map>
#include <vector>
#include <memory>
#include <utility>
#include <unordered_map>
#include <unordered_set>

#include "frontend/optimizer/irpass.h"
#include "frontend/optimizer/optimizer.h"
#include "frontend/optimizer/anf_visitor.h"
#include "ir/manager.h"
#include "ir/func_graph.h"
#include "frontend/operator/ops.h"

namespace mindspore {
namespace opt {
namespace irpass {

// {G, Xs}
class ParameterEliminator : public AnfVisitor {
 public:
  ParameterEliminator() = default;
  ~ParameterEliminator() override = default;

  AnfNodePtr operator()(const OptimizerPtr &, const AnfNodePtr &node) override {
    if (!node->isa<CNode>() || node->func_graph() == nullptr) {
      return nullptr;
    }

    auto &inputs = node->cast<CNodePtr>()->inputs();
    if (!IsValueNode<FuncGraph>(inputs[0])) {
      return nullptr;
    }

    auto inp0_fg = GetValueNode<FuncGraphPtr>(inputs[0]);
    if (inp0_fg->has_flag(FUNC_GRAPH_FLAG_DEFER_INLINE)) {
      return nullptr;
    }
    auto cache_it = cache_.find(inp0_fg);
    if (cache_it != cache_.end()) {
      const auto &unused_parameter_indexes = cache_it->second;
      return EliminateArgs(inp0_fg, unused_parameter_indexes, node);
    }
    return EliminateParametersAndArgs(inp0_fg, node);
  }

 private:
  // First time match the pattern, put the fg in cache and delete unused parameters and args.
  AnfNodePtr EliminateParametersAndArgs(const FuncGraphPtr &fg, const AnfNodePtr &node) {
    const auto &manager_node_users = fg->manager()->node_users();
    const auto &parameters = fg->parameters();
    auto &inputs = node->cast<CNodePtr>()->inputs();
    std::vector<AnfNodePtr> new_args = {inputs[0]};
    std::vector<AnfNodePtr> new_parameters;
    std::unordered_set<size_t> unused_parameter_indexes;
    // Traverse to find all unused parameters.
    size_t index = 0;
    for (const auto &parameter : parameters) {
      const auto &node_users_it = manager_node_users.find(parameter);
      if (node_users_it == manager_node_users.end() || node_users_it->second.empty()) {
        unused_parameter_indexes.insert(index);
      }
      index++;
    }
    if (unused_parameter_indexes.empty()) {
      return nullptr;
    }
    // Eliminate the unused parameters
    for (size_t i = 0; i < parameters.size(); i++) {
      if (unused_parameter_indexes.find(i) == unused_parameter_indexes.end()) {
        new_parameters.push_back(parameters[i]);
        new_args.push_back(inputs[i + 1]);
      }
    }
    fg->set_parameters(new_parameters);
    cache_[fg] = unused_parameter_indexes;
    return node->func_graph()->NewCNode(new_args);
  }

  // If find fg in cache_,parameters have been eliminated before, no need eliminate again.
  AnfNodePtr EliminateArgs(const FuncGraphPtr &fg, const std::unordered_set<size_t> &unused_parameter_indexes,
                           const AnfNodePtr &node) {
    const auto &parameters = fg->parameters();
    auto &inputs = node->cast<CNodePtr>()->inputs();
    std::vector<AnfNodePtr> new_args = {inputs[0]};
    if (parameters.size() == inputs.size() - 1) {
      return nullptr;
    }
    if (unused_parameter_indexes.size() + parameters.size() != inputs.size() - 1) {
      MS_LOG(EXCEPTION) << "unused_parameter_indexes.size():" << unused_parameter_indexes.size()
                        << ",parameters.size():" << parameters.size() << ",inputs.size() - 1:" << inputs.size() - 1
                        << " are not correct.";
    }
    for (size_t i = 0; i < inputs.size() - 1; i++) {
      if (unused_parameter_indexes.find(i) == unused_parameter_indexes.end()) {
        new_args.push_back(inputs[i + 1]);
      }
    }
    return node->func_graph()->NewCNode(new_args);
  }

  std::unordered_map<FuncGraphPtr, std::unordered_set<size_t>> cache_;
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_PARAMETER_ELIMINATE_H
