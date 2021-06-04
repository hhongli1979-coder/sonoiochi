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
#include <vector>
#include <utility>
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

class ParameterEliminator {
 public:
  ParameterEliminator() = default;
  virtual ~ParameterEliminator() = default;
  bool operator()(const FuncGraphPtr &func_graph, const OptimizerPtr &optimizer) {
    OrderedMap<FuncGraphPtr, std::vector<CNodePtr>> func_graph_callers;
    const auto &manager = optimizer->resource()->manager();
    for (const auto &node : manager->all_nodes()) {
      // If exist undirect call, don't execute this pass.
      if (IsUndirectCall(node)) {
        return false;
      }
      if (IsCNodeGraph(node)) {
        const auto &fg = GetValueNode<FuncGraphPtr>(node->cast<CNodePtr>()->input(0));
        // Collect all func graphs and callers
        if (func_graph_callers.count(fg) == 0) {
          func_graph_callers[fg] = {node->cast<CNodePtr>()};
        } else {
          func_graph_callers[fg].push_back(node->cast<CNodePtr>());
        }
      }
    }

    bool change = false;
    for (const auto &fg_and_caller : func_graph_callers) {
      const auto &fg = fg_and_caller.first;
      const auto &erase_indexes = EraseUnusedParameters(fg);
      // If no parameter unused, do nothing.
      if (erase_indexes.empty()) {
        continue;
      }
      // Erase the corresponding args.
      change = true;
      for (const auto &caller : fg_and_caller.second) {
        EraseArgs(caller, erase_indexes);
      }
    }
    return change;
  }

 private:
  static std::unordered_set<size_t> EraseUnusedParameters(const FuncGraphPtr &fg) {
    const auto &manager_node_users = fg->manager()->node_users();
    const auto &parameters = fg->parameters();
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
    // Erase unused parameters.
    std::vector<AnfNodePtr> new_parameters;
    for (size_t i = 0; i < parameters.size(); i++) {
      if (unused_parameter_indexes.find(i) == unused_parameter_indexes.end()) {
        new_parameters.push_back(parameters[i]);
      } else {
        MS_LOG(DEBUG) << "Erase parameter:" << parameters[i]->DebugString() << ",index:" << i;
      }
    }
    fg->set_parameters(new_parameters);
    return unused_parameter_indexes;
  }

  static void EraseArgs(const CNodePtr &caller, const std::unordered_set<size_t> &unused_parameter_indexes) {
    const auto &manager = caller->func_graph()->manager();
    std::vector<AnfNodePtr> new_args = {caller->inputs()[0]};
    for (size_t i = 0; i < caller->inputs().size() - 1; i++) {
      if (unused_parameter_indexes.find(i) == unused_parameter_indexes.end()) {
        new_args.push_back(caller->inputs()[i + 1]);
      } else {
        MS_LOG(DEBUG) << "Erase arg:" << caller->inputs()[i + 1]->DebugString() << ",index:" << i;
      }
    }
    auto new_caller = caller->func_graph()->NewCNode(new_args);
    manager->Replace(caller, new_caller);
  }

  static bool IsUndirectCall(const AnfNodePtr &node) {
    if (!node->isa<CNode>()) {
      return false;
    }
    auto cnode = node->cast<CNodePtr>();
    auto input0 = cnode->input(0);
    if (input0->isa<ValueNode>()) {
      return false;
    }
    // If caller's input0 is a cnode or parameter and is not a switch, it's a undirect caller.
    return !IsPrimitiveCNode(input0, prim::kPrimSwitch);
  }
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_PARAMETER_ELIMINATE_H
