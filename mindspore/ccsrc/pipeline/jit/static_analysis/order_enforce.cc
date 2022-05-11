/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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
#include <queue>
#include <vector>
#include <utility>
#include <string>
#include <memory>
#include "utils/hash_map.h"
#include "utils/hash_set.h"
#include "include/common/utils/utils.h"
#include "mindspore/core/ops/core_ops.h"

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
    auto nodes = MakeTopoSortMap();
    for (auto &node : nodes) {
      if (IsPrimitiveCNode(node, prim::kPrimUpdateState)) {
        HandleUpdateState(node);
      } else if (IsPrimitiveCNode(node, prim::kPrimMakeTuple)) {
        // op(MakeTuple(Load, ...)) sometimes do not attach update_state,
        // So need special treatment in order to ensure the exec_order of MakeTuple users.
        HandleMakeTupleUsers(node);
      }
    }
    // After ensuring the correct control edge relationship, then insert the TensorMove operator.
    // In order to store current value of parameter, insert TensorMove for Load:
    // whose refkey appears more than once,
    // or the load is input of call or partial,
    // or the first input of load is call or partial.
    std::vector<CNodePtr> need_insert_loads = GetNeedInsertLoads();
    for (auto &node : need_insert_loads) {
      InsertTensorMoveForLoad(node->cast<CNodePtr>());
    }
  }

 private:
  AnfNodePtrList MakeTopoSortMap() {
    auto nodes = TopoSort(func_graph_->get_return());
    for (size_t i = 0; i < nodes.size(); ++i) {
      (void)topo_sort_map_.emplace(nodes[i], i);
    }
    return nodes;
  }

  void HandleUpdateState(const AnfNodePtr &node) {
    auto update_state = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(update_state);
    const size_t update_state_inputs_size = 3;
    if (update_state->inputs().size() < update_state_inputs_size) {
      MS_LOG(ERROR) << "UpdateState inputs size is less than 3, node is:" << update_state->DebugString();
    }
    if (!HasAbstractUMonad(update_state->input(1))) {
      // Skip UpdateStates for IO.
      return;
    }
    const size_t attach_index = 2;
    auto &attach = update_state->input(attach_index);
    if (IsPrimitiveCNode(attach, prim::kPrimLoad) && IsPrimitiveCNode(attach, prim::kPrimMakeTuple)) {
      // Skip UpdateState for Loads.
      return;
    }
    // Check previous update_state.
    auto &prev_u = update_state->input(1);
    if (!IsPrimitiveCNode(prev_u, prim::kPrimUpdateState)) {
      // Skip if previous is not UpdateState (maybe a U).
      return;
    }
    // Search side effect cnodes that use previous update_state as input.
    auto side_effect_nodes = FindNodeUsers(prev_u, [&update_state](const AnfNodePtr &user_node) {
      return (user_node != update_state) && !IsPrimitiveCNode(user_node, prim::kPrimLoad);
    });
    // For such side effect cnodes, try enfore order for them.
    for (auto &side_effect_node : side_effect_nodes) {
      HandleSideEffectNode(side_effect_node->cast<CNodePtr>(), prev_u->cast<CNodePtr>());
    }
  }

  bool HasLoadInput(const CNodePtr &cnode) {
    auto &inputs = cnode->inputs();
    return std::any_of(inputs.begin() + 1, inputs.end(),
                       [](const AnfNodePtr &input) { return IsPrimitiveCNode(input, prim::kPrimLoad); });
  }

  std::vector<AnfNodePtr> FindUpdateStateUsers(const AnfNodePtr &node) {
    auto &node_users = manager_->node_users();
    auto iter = node_users.find(node);
    if (iter == node_users.end()) {
      return {};
    }
    std::vector<AnfNodePtr> update_states;
    auto &users = iter->second;
    for (auto &user : users) {
      auto &user_node = user.first;
      if (IsPrimitiveCNode(user_node, prim::kPrimUpdateState)) {
        (void)update_states.emplace_back(user_node);
        continue;
      }
      if (IsPrimitiveCNode(user_node, prim::kPrimMakeTuple)) {
        auto make_tuple_users = FindUpdateStateUsers(user_node);
        (void)update_states.insert(update_states.end(), make_tuple_users.begin(), make_tuple_users.end());
      }
    }
    return update_states;
  }

  AnfNodePtr FindLastUpdateState(const CNodePtr &cnode) {
    auto &inputs = cnode->inputs();
    // Find all update_state nodes from the user of input load nodes.
    std::vector<AnfNodePtr> all_update_states;
    for (size_t index = 1; index < inputs.size(); index++) {
      auto &input = inputs[index];
      if (IsPrimitiveCNode(input, prim::kPrimLoad)) {
        std::vector<AnfNodePtr> update_states = FindUpdateStateUsers(input);
        (void)all_update_states.insert(all_update_states.end(), update_states.begin(), update_states.end());
      }
    }
    // Find the last update_state by topo sort order.
    auto last_update_state =
      std::max_element(all_update_states.begin(), all_update_states.end(),
                       [this](const AnfNodePtr &a, const AnfNodePtr &b) { return IsBefore(a, b); });
    if (last_update_state == all_update_states.end()) {
      return nullptr;
    }
    return *last_update_state;
  }

  // Convert:
  // load1 = Load(para1, u1)
  // load2 = Load(para2, u2)
  // maketuple1 = MakeTuple(inputs, load1, load2) # the make_tuple we should handle.
  // addn = AddN(maketupe1) # or other-op, user of the make_tuple
  // maketuple2 = MakeTuple(load1, load2)  # load user
  // u3 = UpdateState(u', maketuple2)  # the last update_state for load users.
  // assign = Assign(para2, inputs, u3)
  // To:
  // load1 = Load(para1, u1)
  // load2 = Load(para2, u2)
  // maketuple1 = MakeTuple(inputs, load1, load2)
  // addn = AddN(maketupe1)
  // maketuple2 = MakeTuple(load1, load2)
  // u3 = UpdateState(u', maketuple2, addn) # need put addn or other-op into u3 inputs
  // assign = Assign(para2, inputs, u3)
  void HandleMakeTupleUsers(const AnfNodePtr &node) {
    auto maketuple = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(maketuple);
    if (!HasLoadInput(maketuple)) {
      // MakeTuple without Load input.
      return;
    }
    // Find the last update_state node from users of input Loads.
    auto update_state = FindLastUpdateState(maketuple);
    if (update_state == nullptr) {
      return;
    }
    // Users of the make_tuple.
    auto maketuple_users = FindNodeUsers(maketuple, [](const AnfNodePtr &user_node) {
      // Push and Pull at the end of the execution order,
      // In order to ensure push and pull operator cut into the same graph,
      // we do not put push operator into updatestate.
      return !IsPrimitiveCNode(user_node, prim::kPrimPush);
    });
    // Attach make_tuple users to the update_state.
    auto update_state_cnode = update_state->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(update_state_cnode);
    AddInputEdges(update_state_cnode, maketuple_users);
  }

  bool IsRef(const AnfNodePtr &node) {
    auto &abs = node->abstract();
    return abs != nullptr && abs->isa<abstract::AbstractRef>();
  }

  bool IsSpecialPrimitive(const AnfNodePtr &node) const {
    return IsPrimitiveCNode(node, prim::kPrimExpandDims) || IsPrimitiveCNode(node, prim::kPrimBatchNormGrad);
  }

  // Gets primitive if the node is a primitive value node.
  PrimitivePtr GetPrimitive(const AnfNodePtr &node) {
    PrimitivePtr prim = GetValueNode<PrimitivePtr>(node);
    auto do_sig = dyn_cast<mindspore::prim::DoSignaturePrimitive>(prim);
    if (do_sig) {
      auto val = do_sig->function();
      return dyn_cast<Primitive>(val);
    }
    return prim;
  }

  bool IsSpecialParallelPrimitive(const AnfNodePtr &node) {
    auto cnode = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    auto prim = GetPrimitive(cnode->input(0));
    if (prim == nullptr) {
      return false;
    }
    if (prim->HasAttr(GRAPH_FLAG_ORDER_ENFORCE_SKIP)) {
      return true;
    }
    return false;
  }

  void HandleSideEffectNode(const CNodePtr &cnode, const CNodePtr &update_state) {
    MS_EXCEPTION_IF_NULL(cnode);
    // Find refs from the cnode inputs.
    auto &inputs = cnode->inputs();
    for (size_t i = 1; i < inputs.size(); ++i) {
      auto &input = inputs[i];
      // Skip non-ref input and update_state.
      if (!IsRef(input) || input == update_state) {
        continue;
      }
      // The input is a ref (of parameter), find load nodes for it.
      auto loads = FindLoadNodes(input);
      for (auto &load : loads) {
        // Find user nodes of the Load.
        auto load_users = FindLoadUsers(load);
        mindspore::HashSet<AnfNodePtr> real_users;
        for (auto &load_user : load_users) {
          // Check the special operator, only one level of user is considered for now.
          if (IsSpecialPrimitive(load_user)) {
            auto special_real_users = FindNodeUsers(load_user);
            real_users.insert(special_real_users.begin(), special_real_users.end());
          } else if (IsSpecialParallelPrimitive(load_user)) {
            auto parallel__users = FindParallelNodeUsers(load_user);
            real_users.insert(parallel__users.begin(), parallel__users.end());
          } else {
            (void)real_users.insert(load_user);
          }
        }
        AddInputEdges(update_state, real_users);
      }
    }
  }

  bool IsInUpdateState(const AnfNodePtr &load_user, const CNodePtr &update_state) {
    MS_EXCEPTION_IF_NULL(update_state);
    const size_t attach_index = 2;
    const size_t input_size = update_state->inputs().size();
    for (size_t index = attach_index; index < input_size; index++) {
      auto &attach = update_state->input(index);
      if (attach == load_user) {
        return true;
      }
      if (IsPrimitiveCNode(attach, prim::kPrimMakeTuple)) {
        auto attach_cnode = attach->cast<CNodePtr>();
        auto &inputs = attach_cnode->inputs();
        auto iter = std::find(inputs.begin() + 1, inputs.end(), load_user);
        if (iter != inputs.end()) {
          return true;
        }
      }
    }
    return false;
  }

  // Add load users as input edges of the update_state node.
  void AddInputEdges(const CNodePtr &update_state, const mindspore::HashSet<AnfNodePtr> &load_users) {
    auto sorted_load_users = SortLoadUsers(load_users);
    for (auto &load_user : sorted_load_users) {
      if (IsPrimitiveCNode(load_user, prim::kPrimMakeTuple) || IsPrimitiveCNode(load_user, prim::kPrimUpdateState)) {
        continue;
      }
      if (!IsDependOn(load_user, update_state)) {
        (void)processed_nodes_.insert(load_user);
        if (!IsInUpdateState(load_user, update_state)) {
          manager_->AddEdge(update_state, load_user);
        }
      }
    }
  }

  // Sort load users by their topo sort order.
  std::vector<AnfNodePtr> SortLoadUsers(const mindspore::HashSet<AnfNodePtr> &load_users) {
    std::vector<AnfNodePtr> vec{load_users.begin(), load_users.end()};
    std::sort(vec.begin(), vec.end(), [this](const AnfNodePtr &a, const AnfNodePtr &b) { return IsBefore(a, b); });
    return vec;
  }

  // Check if the load user node depend on the given UpdateState node.
  bool IsDependOn(const AnfNodePtr &load_user, const AnfNodePtr &update_state) {
    size_t update_state_order = topo_sort_map_[update_state];
    if (topo_sort_map_[load_user] < update_state_order) {
      return false;
    }
    auto user_cnode = dyn_cast<CNode>(load_user);
    if (user_cnode == nullptr) {
      return false;
    }
    auto seen = NewSeenGeneration();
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
        if (topo_sort_map_[input] < update_state_order) {
          // Skip input nodes that before the UpdateState node.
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

  bool IsBefore(const AnfNodePtr &node1, const AnfNodePtr &node2) {
    return topo_sort_map_[node1] < topo_sort_map_[node2];
  }

  using PredFunc = std::function<bool(const AnfNodePtr &)>;

  // Find user nodes for the given node.
  mindspore::HashSet<AnfNodePtr> FindNodeUsers(const AnfNodePtr &node, const PredFunc &pred = nullptr) {
    auto &node_users = manager_->node_users();
    auto iter = node_users.find(node);
    if (iter == node_users.end()) {
      return {};
    }
    mindspore::HashSet<AnfNodePtr> users;
    for (auto &user : iter->second) {
      auto &user_node = user.first;
      if (pred == nullptr || pred(user_node)) {
        (void)users.emplace(user_node);
      }
    }
    return users;
  }

  // Find real user nodes for the given parallel nodes.
  mindspore::HashSet<AnfNodePtr> FindParallelNodeUsers(const AnfNodePtr &node) {
    auto &node_users = manager_->node_users();
    auto iter = node_users.find(node);
    if (iter == node_users.end()) {
      return {};
    }
    mindspore::HashSet<AnfNodePtr> users;
    for (auto &user : iter->second) {
      auto &user_node = user.first;
      if (!IsSpecialParallelPrimitive(user_node)) {
        (void)users.emplace(user_node);
      } else {
        mindspore::HashSet<AnfNodePtr> real_users;
        real_users = FindParallelNodeUsers(user_node);
        users.insert(real_users.begin(), real_users.end());
      }
    }
    return users;
  }

  // Find Load or parameter users as the candidate nodes to enforce order of execution.
  mindspore::HashSet<AnfNodePtr> FindLoadUsers(const AnfNodePtr &load_or_param) {
    return FindNodeUsers(load_or_param, [this](const AnfNodePtr &user_node) {
      // Skip processed nodes.
      return processed_nodes_.find(user_node) == processed_nodes_.end();
    });
  }

  // Find Load nodes for a parameter.
  mindspore::HashSet<AnfNodePtr> FindLoadNodes(const AnfNodePtr &param) {
    return FindNodeUsers(param, [this](const AnfNodePtr &user_node) {
      // Search for Load nodes only.
      return IsPrimitiveCNode(user_node, prim::kPrimLoad);
    });
  }

  std::shared_ptr<std::vector<AnfNodePtr>> VisitNodeListRecursive(
    const AnfNodePtrList &nodes, const std::shared_ptr<std::vector<int64_t>> &indexes,
    const std::shared_ptr<HashSet<AnfNodePtr>> &visit_nodes, const std::function<bool(const AnfNodePtr)> &stop_func,
    AnfNodePtr *top_call_node) {
    auto ret = std::make_shared<std::vector<AnfNodePtr>>();
    for (const auto &node : nodes) {
      auto branch_i_indexes = std::make_shared<std::vector<int64_t>>(*indexes);
      auto branch_i_visited_nodes = std::make_shared<HashSet<AnfNodePtr>>(*visit_nodes);
      auto branch_i_ret = VisitNodeRecursive(node, branch_i_indexes, branch_i_visited_nodes, stop_func, top_call_node);
      // Merge all branches' visit results.
      (void)ret->insert(ret->end(), branch_i_ret->begin(), branch_i_ret->end());
    }
    return ret;
  }

  std::shared_ptr<AnfNodePtrList> VisitNodeRecursive(const AnfNodePtr &node,
                                                     const std::shared_ptr<std::vector<int64_t>> &indexes,
                                                     const std::shared_ptr<HashSet<AnfNodePtr>> &visit_nodes,
                                                     const std::function<bool(const AnfNodePtr)> &stop_func,
                                                     AnfNodePtr *top_call_node) {
    auto ret = std::make_shared<std::vector<AnfNodePtr>>();
    // If is a call circle, return a current node.
    if (stop_func(node) || visit_nodes->find(node) != visit_nodes->end()) {
      ret->push_back(node);
      return ret;
    }
    (void)visit_nodes->insert(node);
    if (IsFuncGraphCallNode(node)) {
      // Record the outer most call node.
      if (*top_call_node == nullptr) {
        *top_call_node = node;
      }
      auto call_node = node->cast<CNodePtr>();
      auto function_node = call_node->input(0);
      auto func_graphs = GetFuncGraphs(function_node);
      AnfNodePtrList nodes;
      std::transform(func_graphs.cbegin(), func_graphs.cend(), std::back_inserter(nodes),
                     [](const FuncGraphPtr &fg) { return fg->output(); });
      return VisitNodeListRecursive(nodes, indexes, visit_nodes, stop_func, top_call_node);
    }
    if (IsPrimitiveCNode(node, prim::kPrimDepend)) {
      return VisitNodeRecursive(node->cast<CNodePtr>()->input(kRealInputIndexInDepend), indexes, visit_nodes, stop_func,
                                top_call_node);
    }
    if (IsPrimitiveCNode(node, prim::kPrimTupleGetItem)) {
      auto tuple_getitem = node->cast<CNodePtr>();
      auto cur_index = GetValue<int64_t>(GetValueNode(tuple_getitem->input(kInputNodeOutputIndexInTupleGetItem)));
      indexes->push_back(cur_index);
      auto real_node = VisitNodeRecursive(tuple_getitem->input(kRealInputNodeIndexInTupleGetItem), indexes, visit_nodes,
                                          stop_func, top_call_node);
      return VisitNodeListRecursive(*real_node, indexes, visit_nodes, stop_func, top_call_node);
    }
    if (IsPrimitiveCNode(node, prim::kPrimMakeTuple)) {
      // Visit start from make tuple, return the current node.
      if (indexes->empty()) {
        MS_LOG(INFO) << "indexes empty, node:" << node->DebugString();
        ret->push_back(node);
        return ret;
      }
      auto top_index = indexes->back();
      indexes->pop_back();
      ret->push_back(node->cast<CNodePtr>()->input(top_index + 1));
      return ret;
    }
    ret->push_back(node);
    return ret;
  }

  // Visit node, pass through the func graph call node.
  std::shared_ptr<std::vector<AnfNodePtr>> VisitLoadInput(const AnfNodePtr &node, bool *is_call_out) {
    auto indexes = std::make_shared<std::vector<int64_t>>();
    AnfNodePtr top_call_node = nullptr;
    auto visit_nodes = std::make_shared<HashSet<AnfNodePtr>>();
    auto stop_nothing = [](const AnfNodePtr &) { return false; };
    auto ret = VisitNodeRecursive(node, indexes, visit_nodes, stop_nothing, &top_call_node);
    *is_call_out = top_call_node != nullptr;
    return ret;
  }

  // Visit node, don't pass through the func graph call node.
  AnfNodePtr VisitFuncGraphCallArg(const AnfNodePtr &node) {
    auto indexes = std::make_shared<std::vector<int64_t>>();
    AnfNodePtr top_call_node = nullptr;
    auto visit_nodes = std::make_shared<HashSet<AnfNodePtr>>();
    auto ret = VisitNodeRecursive(node, indexes, visit_nodes, IsFuncGraphCallNode, &top_call_node);
    if (ret->empty()) {
      MS_LOG(EXCEPTION) << "Visit node:" << node->DebugString() << " fail , ret empty.";
    }
    return ret->back();
  }

  std::string GetRealNodeRefKey(const AnfNodePtr &node) {
    auto abs = node->abstract();
    MS_EXCEPTION_IF_NULL(abs);
    auto abs_ref = abs->cast<abstract::AbstractRefPtr>();
    if (abs_ref == nullptr) {
      MS_LOG(WARNING) << "Null abs ref of node:" << node->DebugString() << ", node abs:" << abs->ToString()
                      << ".Please set the abstract of node correctly.";
      return "";
    }
    auto ref_key = abs_ref->ref_key_value()->cast<RefKeyPtr>();
    if (ref_key == nullptr) {
      MS_LOG(EXCEPTION) << "Get null refkey of node:" << node->DebugString()
                        << ",value:" << abs_ref->ref_key_value()->ToString();
    }
    auto ref_key_name = ref_key->name();
    if (ref_key_name == "") {
      MS_LOG(EXCEPTION) << "RefKey's name can't be empty.Node:" << node->DebugString();
    }
    return ref_key_name;
  }

  std::vector<std::string> GetRefKey(const AnfNodePtr &node, bool *is_call_out) {
    // Must visit node to check whether the node is a call output.
    auto real_nodes = VisitLoadInput(node, is_call_out);
    std::vector<std::string> ref_keys;
    static const std::vector<PrimitivePtr> parallel_wrongly_insert_nodes = {prim::kPrimAllGather, prim::kPrimMirror,
                                                                            prim::kPrimReceive, prim::kPrimSplit};
    for (const auto &real_node : *real_nodes) {
      // Avoid parallel special nodes:AllGather,_MirrorOperator, Receive, Split,  which insert at wrong position.
      if (std::any_of(parallel_wrongly_insert_nodes.cbegin(), parallel_wrongly_insert_nodes.cend(),
                      [&real_node](const PrimitivePtr &prim) { return IsPrimitiveCNode(real_node, prim); })) {
        return {};
      }
      // Some wrongly not AbstractRef type node as input of Load, raise a warning and won't record refkey.
      auto ref_key = GetRealNodeRefKey(real_node);
      if (ref_key == "") {
        return {};
      }
      ref_keys.push_back(ref_key);
    }
    if (IS_OUTPUT_ON(DEBUG)) {
      for (size_t i = 0; i < ref_keys.size(); i++) {
        MS_LOG(DEBUG) << "Rekey[" << i << "]:" << ref_keys[i];
      }
    }
    return ref_keys;
  }

  std::vector<CNodePtr> GetAllLoads(const AnfNodePtrList &check_nodes) {
    std::vector<CNodePtr> need_insert_loads;
    for (auto &node : check_nodes) {
      if (IsPrimitiveCNode(node, prim::kPrimLoad)) {
        auto load = node->cast<CNodePtr>();
        (void)need_insert_loads.emplace_back(load);
      }
    }
    return need_insert_loads;
  }

  std::vector<CNodePtr> FilterLoads(const std::map<std::string, std::vector<CNodePtr>> &all_loads,
                                    const std::set<CNodePtr> &call_out_loads,
                                    const std::set<CNodePtr> &call_arg_loads) {
    // Use seen to avoid repeatedly inserting same load.
    size_t new_seen = NewSeenGeneration();
    std::vector<CNodePtr> need_insert_loads;
    auto record_load = [&new_seen, &need_insert_loads](const CNodePtr &node) {
      if (node->seen_ == new_seen) {
        return;
      }
      node->seen_ = new_seen;
      need_insert_loads.push_back(node);
    };
    std::for_each(call_out_loads.cbegin(), call_out_loads.cend(), record_load);
    std::for_each(call_arg_loads.cbegin(), call_arg_loads.cend(), record_load);
    for (const auto &it : all_loads) {
      const auto &loads = it.second;
      if (loads.size() > 1) {
        std::for_each(loads.cbegin(), loads.cend(), record_load);
      }
    }
    return need_insert_loads;
  }

  std::vector<CNodePtr> GetNeedInsertLoads() {
    const auto &check_nodes = TopoSort(func_graph_->get_return());
    static const bool enable_all_load = common::GetEnv("MS_DEV_ENABLE_LOAD_INSERT_TENSORMOVE") == "1";
    // Insert TensorMove for all Load nodes
    if (enable_all_load) {
      return GetAllLoads(check_nodes);
    }
    std::map<std::string, std::vector<CNodePtr>> all_loads;
    std::set<CNodePtr> call_out_loads;
    std::set<CNodePtr> call_arg_loads;
    for (const auto &node : check_nodes) {
      if (IsPrimitiveCNode(node, prim::kPrimLoad)) {
        auto load = node->cast<CNodePtr>();
        bool is_call_out = false;
        auto ref_key_names = GetRefKey(load->input(kLoadRealInput), &is_call_out);
        // Record all loads here.
        for (auto &ref_key_name : ref_key_names) {
          all_loads[ref_key_name].push_back(load);
        }
        // Call out is a ref type, include switch call and simple call.
        if (is_call_out) {
          (void)call_out_loads.insert(load);
        }
        continue;
      }
      // Call and partial args load check.
      if (!IsPrimitiveCNode(node, prim::kPrimPartial) && !IsFuncGraphCallNode(node)) {
        continue;
      }
      auto call_or_partial = node->cast<CNodePtr>();
      for (size_t i = 1; i < call_or_partial->inputs().size(); i++) {
        const auto arg_i = call_or_partial->inputs()[i];
        auto real_node = VisitFuncGraphCallArg(arg_i);
        if (IsPrimitiveCNode(real_node, prim::kPrimLoad)) {
          (void)call_arg_loads.insert(real_node->cast<CNodePtr>());
        }
      }
    }
    return FilterLoads(all_loads, call_out_loads, call_arg_loads);
  }

  void InsertTensorMoveForLoad(const CNodePtr &node) {
    if (!IsPrimitiveCNode(node, prim::kPrimLoad)) {
      return;
    }
    auto prim = std::make_shared<Primitive>(kTensorMoveOpName);
    std::vector<AnfNodePtr> new_inputs{NewValueNode(prim)};
    (void)new_inputs.emplace_back(node);
    auto real_load = func_graph_->NewCNode(new_inputs);
    real_load->set_abstract(node->abstract());
    MS_LOG(DEBUG) << "Insert TensorMove " << real_load->DebugString() << " for load " << node->DebugString();
    (void)manager_->Replace(node, real_load);
  }

  const FuncGraphPtr &func_graph_;
  FuncGraphManagerPtr manager_;
  mindspore::HashMap<AnfNodePtr, size_t> topo_sort_map_;
  mindspore::HashSet<AnfNodePtr> processed_nodes_;
};
}  // namespace

// Enforce order of execution for Load users node.
void OrderEnforce(const FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(func_graph);
  OrderEnforcer enforcer(func_graph);
  enforcer.Run();
  auto fg_used_total = func_graph->func_graphs_used_total();
  for (auto &fg : fg_used_total) {
    OrderEnforcer fg_enforcer(fg);
    fg_enforcer.Run();
  }
}
}  // namespace mindspore::pipeline
