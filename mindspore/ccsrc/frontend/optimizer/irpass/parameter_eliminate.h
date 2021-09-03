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
#include <memory>
#include <tuple>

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
    const auto &manager = func_graph->manager();
    MS_EXCEPTION_IF_NULL(manager);
    bool changes = false;
    bool change = true;
    while (change) {
      change = false;
      auto tr = manager->Transact();
      const auto &[fg, callers, unuse_indexes] = SearchFuncGraphCallers(func_graph);
      if (fg == nullptr) {
        break;
      }
      for (auto caller : callers) {
        // Erase switch 2 branch's unused parameters.
        if (IsPrimitiveCNode(caller, prim::kPrimSwitch)) {
          change = EraseSwitchParameter(caller, fg, &tr);
        } else {
          EraseUnusedParameters(fg, unuse_indexes, &tr);
          // Erase the corresponding args.
          EraseArgs(caller, unuse_indexes, &tr);
          change = true;
        }
      }
      if (change) {
        tr.Commit();
      }
      changes = changes | change;
    }
    return changes;
  }

 private:
  static std::vector<CNodePtr> GetCallers(const FuncGraphPtr &fg) {
    const auto &fg_caller_and_indexes = fg->func_graph_cnodes_index();
    std::vector<CNodePtr> caller_cnodes = {};
    // Find all caller of fg.
    for (const auto &it : fg_caller_and_indexes) {
      const auto &[caller_cnode, index] = *it.first;
      // If input index != 0 and caller is not switch, the caller is a indirect caller, can't erase the parameter of
      // graph.Because in this situation ValueNode<FuncGraph> is a input of Return or of MakeTuple.
      if (index != 0 && !IsPrimitiveCNode(caller_cnode, prim::kPrimSwitch)) {
        return {};
      }
      MS_LOG(DEBUG) << "Get caller node:" << caller_cnode->DebugString();
      caller_cnodes.push_back(caller_cnode->cast<CNodePtr>());
    }
    return caller_cnodes;
  }

  static std::unordered_set<size_t> GetUnusedParameters(const FuncGraphPtr &fg) {
    if (fg->has_flag(FUNC_GRAPH_FLAG_DEFER_INLINE)) {
      return {};
    }
    const auto &parameters = fg->parameters();
    MS_EXCEPTION_IF_NULL(fg->manager());
    const auto &manager_node_users = fg->manager()->node_users();
    size_t index = 0;
    std::unordered_set<size_t> unused_parameter_indexes;
    for (const auto &parameter : parameters) {
      const auto &node_users_it = manager_node_users.find(parameter);
      if (node_users_it == manager_node_users.end() || node_users_it->second.empty()) {
        MS_LOG(DEBUG) << "fg:" << fg->debug_info()->debug_id() << "Get unused index:" << index;
        unused_parameter_indexes.insert(index);
      }
      index++;
    }
    return unused_parameter_indexes;
  }

  static std::tuple<FuncGraphPtr, std::vector<CNodePtr>, std::unordered_set<size_t>> SearchFuncGraphCallers(
    const FuncGraphPtr &func_graph) {
    for (const auto &fg : func_graph->func_graphs_used_total()) {
      const auto &unused_parameters = GetUnusedParameters(fg);
      if (!unused_parameters.empty()) {
        MS_LOG(INFO) << "fg:" << fg->debug_info()->debug_id() << "has parameter unused";
        const auto &callers = GetCallers(fg);
        if (!callers.empty()) {
          return {fg, callers, unused_parameters};
        }
      }
    }
    return {nullptr, {}, {}};
  }

  static void EraseUnusedParameters(const FuncGraphPtr &fg, std::unordered_set<size_t> unused_parameter_indexes,
                                    FuncGraphTransaction *tr) {
    const auto &parameters = fg->parameters();
    // Erase unused parameters.
    std::vector<AnfNodePtr> new_parameters;
    for (size_t i = 0; i < parameters.size(); i++) {
      if (unused_parameter_indexes.find(i) == unused_parameter_indexes.end()) {
        new_parameters.push_back(parameters[i]);
      } else {
        MS_LOG(DEBUG) << "Erase parameter:" << parameters[i]->DebugString() << ",index:" << i;
      }
    }
    tr->SetParameters(fg, new_parameters);
  }

  static void EraseArgs(const CNodePtr &caller, const std::unordered_set<size_t> &unused_parameter_indexes,
                        FuncGraphTransaction *tr) {
    std::vector<AnfNodePtr> new_args = {caller->inputs()[0]};
    for (size_t i = 0; i < caller->inputs().size() - 1; i++) {
      if (unused_parameter_indexes.find(i) == unused_parameter_indexes.end()) {
        new_args.push_back(caller->inputs()[i + 1]);
      } else {
        MS_LOG(DEBUG) << "Erase arg:" << caller->inputs()[i + 1]->DebugString() << ",index:" << i;
      }
    }
    TraceGuard trace_guard(std::make_shared<TraceCopy>(caller->debug_info()));
    auto new_caller = caller->func_graph()->NewCNode(new_args);
    new_caller->set_abstract(caller->abstract());
    tr->Replace(caller, new_caller);
  }

  static AnfNodePtr CreateNewPartial(const FuncGraphPtr cur_fg, const AnfNodePtr &call_fg,
                                     const std::vector<AnfNodePtr> &args,
                                     const std::unordered_set<size_t> &unused_indexs) {
    std::vector<AnfNodePtr> partial_inputs = {NewValueNode(prim::kPrimPartial), call_fg};
    for (size_t i = 0; i < args.size(); i++) {
      if (unused_indexs.find(i) == unused_indexs.end()) {
        partial_inputs.push_back(args[i]);
      } else {
        MS_LOG(DEBUG) << "Erase arg:" << args[i]->DebugString() << " of fg:" << cur_fg->debug_info()->debug_id();
      }
    }
    auto partial = cur_fg->NewCNode(partial_inputs);
    partial->set_abstract(call_fg->abstract());
    return partial;
  }

  bool EraseSwitchParameter(const CNodePtr &switch_node, const FuncGraphPtr &fg, FuncGraphTransaction *tr) {
    FuncGraphPtr true_branch_fg = nullptr;
    FuncGraphPtr false_branch_fg = nullptr;
    //    auto switch_node = caller;
    if (fg == GetValueNode<FuncGraphPtr>(switch_node->input(2))) {
      true_branch_fg = fg;
      false_branch_fg = GetValueNode<FuncGraphPtr>(switch_node->input(3));
    } else {
      false_branch_fg = fg;
      true_branch_fg = GetValueNode<FuncGraphPtr>(switch_node->input(2));
    }
    if (true_branch_fg == nullptr || false_branch_fg == nullptr) {
      MS_LOG(DEBUG) << "Get another graph failed!";
      return false;
    }
    auto false_unused_parameters = GetUnusedParameters(false_branch_fg);
    auto true_unused_parameters = GetUnusedParameters(true_branch_fg);
    EraseUnusedParameters(false_branch_fg, false_unused_parameters, tr);
    EraseUnusedParameters(true_branch_fg, true_unused_parameters, tr);
    // Erase the corresponding args.
    const auto &manager = fg->manager();
    const auto &node_users = manager->node_users();
    auto it = node_users.find(switch_node);
    if (it == node_users.end() || it->second.size() != 1) {
      MS_LOG(EXCEPTION) << "Switch node:" << switch_node->DebugString() << " has more than 1 user.";
    }
    const auto &switch_caller = it->second.begin()->first->cast<CNodePtr>();
    const auto &switch_caller_inputs = switch_caller->inputs();
    auto partial_fg = switch_node->func_graph();
    auto args = std::vector<AnfNodePtr>(switch_caller_inputs.begin() + 1, switch_caller_inputs.end());
    auto partial1 = CreateNewPartial(partial_fg, switch_node->input(2), args, true_unused_parameters);
    auto pratial2 = CreateNewPartial(partial_fg, switch_node->input(3), args, false_unused_parameters);
    auto new_switch = partial_fg->NewCNode({switch_node->input(0), switch_node->input(1), partial1, pratial2});
    new_switch->set_abstract(switch_node->abstract());
    auto new_switch_caller = partial_fg->NewCNode({new_switch});
    new_switch_caller->set_abstract(switch_caller->abstract());
    tr->Replace(switch_caller, new_switch_caller);
    return true;
  }
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_PARAMETER_ELIMINATE_H
