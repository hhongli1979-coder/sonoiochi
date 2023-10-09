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

#include "plugin/device/ascend/optimizer/ge/unfold_nested_tuple.h"

#include <memory>
#include <vector>
#include <string>
#include <unordered_map>
#include "ops/sequence_ops.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace opt {
namespace {
bool IsTupleInput(const AnfNodePtr &input) {
  MS_EXCEPTION_IF_NULL(input);
  auto abs = input->abstract();
  MS_EXCEPTION_IF_NULL(abs);
  if (abs->isa<abstract::AbstractSequence>()) {
    return true;
  }
  return false;
}

void GetUnfoldInput(const AnfNodePtr &node, std::vector<AnfNodePtr> *unfold_nodes) {
  std::vector<AnfNodePtr> nodes;
  CNodePtr cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  auto inputs = cnode->inputs();
  for (size_t idx = 1; idx < inputs.size(); ++idx) {
    auto input_node = inputs[idx];
    if (IsTupleInput(input_node)) {
      GetUnfoldInput(input_node, &nodes);
    } else {
      nodes.push_back(input_node);
    }
  }
  unfold_nodes->insert(unfold_nodes->end(), nodes.begin(), nodes.end());
}

bool ReplaceTupleGetitemNode(const std::unordered_map<AnfNodePtr, size_t> &unfold_nodes_to_index,
                             const AnfNodePtr &new_make_tuple_node, const AnfNodePtr &user_node) {
  auto user_cnode = user_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(user_cnode);
  auto idx_node = user_cnode->input(kInputNodeOutputIndexInTupleGetItem);
  auto idx = AnfUtils::GetIntValue(idx_node);
  auto real_node = common::AnfAlgo::VisitKernelWithReturnType(user_node, idx).first;
  MS_EXCEPTION_IF_NULL(real_node);
  auto real_node_iter = unfold_nodes_to_index.find(real_node);
  if (real_node_iter != unfold_nodes_to_index.end()) {
    size_t real_node_idx = real_node_iter->second;
    auto new_index_node = NewValueNode(SizeToLong(real_node_idx));
    user_cnode->set_input(kRealInputNodeIndexInTupleGetItem, new_make_tuple_node);
    user_cnode->set_input(kInputNodeOutputIndexInTupleGetItem, new_index_node);
    user_cnode->set_abstract(real_node->abstract());
    return true;
  } else {
    return false;
  }
}

void RepalceMakeTupleNode(const AnfNodePtr &node, const AnfNodePtr &user_node, int user_idx) {
  // node: TupleGetitem with tuple output, user_node: MakeTuple node connected with TupleGetitem
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(user_node);
  CNodePtr cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  auto input_node = cnode->input(kRealInputNodeIndexInTupleGetItem);
  auto idx_node = cnode->input(kInputNodeOutputIndexInTupleGetItem);
  auto tuplegetitem_idx = AnfUtils::GetIntValue(idx_node);
  CNodePtr input_cnode = input_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(input_cnode);
  auto real_maketuple_node = input_cnode->input(tuplegetitem_idx + kIndex1);
  std::vector<AnfNodePtr> real_unfold_inputs;
  GetUnfoldInput(real_maketuple_node, &real_unfold_inputs);
  CNodePtr user_cnode = user_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(user_cnode);
  std::vector<AnfNodePtr> user_cnode_inputs = user_cnode->inputs();
  std::vector<AnfNodePtr> new_user_node_inputs{NewValueNode(std::make_shared<Primitive>(kMakeTupleOpName))};
  std::vector<AbstractBasePtr> abstract_list;
  for (size_t idx = 1; idx < LongToSize(user_idx); ++idx) {
    auto input = user_cnode_inputs[idx];
    MS_EXCEPTION_IF_NULL(input);
    new_user_node_inputs.push_back(input);
    abstract_list.push_back(input->abstract());
  }
  for (size_t idx = 0; idx < real_unfold_inputs.size(); ++idx) {
    auto input = real_unfold_inputs[idx];
    MS_EXCEPTION_IF_NULL(input);
    new_user_node_inputs.push_back(input);
    abstract_list.push_back(input->abstract());
  }
  for (size_t idx = user_idx + 1; idx < user_cnode_inputs.size(); ++idx) {
    auto input = user_cnode_inputs[idx];
    MS_EXCEPTION_IF_NULL(input);
    new_user_node_inputs.push_back(input);
    abstract_list.push_back(input->abstract());
  }
  user_cnode->set_inputs(new_user_node_inputs);
  user_cnode->set_abstract(std::make_shared<abstract::AbstractTuple>(abstract_list));
}

void ProcessFoldTupleGetitem(const FuncGraphPtr &func_graph, const FuncGraphManagerPtr &manager, const AnfNodePtr &node,
                             const std::unordered_map<AnfNodePtr, size_t> &unfold_nodes_to_index,
                             const AnfNodePtr &new_make_tuple_node) {
  // Tuplegetitem node has tuple abstract.
  // 1. Tuplegetitem is used by maketuple, replace this node with unfold nodes;
  // 2. Tuplegetitem is used by tuplegetitem, replace this node with real input.
  MS_EXCEPTION_IF_NULL(node);
  CNodePtr cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  MS_EXCEPTION_IF_NULL(manager);
  auto &users = manager->node_users();
  auto it = users.find(node);
  if (it != users.end()) {
    for (auto user : it->second) {
      auto user_node = user.first;
      auto user_idx = user.second;
      MS_EXCEPTION_IF_NULL(user_node);
      if (IsPrimitiveCNode(user_node, prim::kPrimMakeTuple)) {
        RepalceMakeTupleNode(node, user_node, user_idx);
      } else if (IsPrimitiveCNode(user_node, prim::kPrimTupleGetItem)) {
        (void)ReplaceTupleGetitemNode(unfold_nodes_to_index, new_make_tuple_node, user_node);
      } else {
        MS_LOG(ERROR) << "TupleGetitem node should be connected with a tuplegetitem or a maketuple node";
        continue;
      }
    }
  } else {
    MS_LOG(INFO) << "TupleGetitem node: " << node->fullname_with_scope() << " has not been used by other node.";
  }
}

bool IsNestedTuple(const AnfNodePtr &node, std::vector<AnfNodePtr> *unfold_nodes,
                   std::unordered_map<AnfNodePtr, size_t> *unfold_nodes_to_index) {
  MS_EXCEPTION_IF_NULL(node);
  CNodePtr cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  auto inputs = cnode->inputs();
  for (size_t idx = 1; idx < inputs.size(); ++idx) {
    auto input = inputs[idx];
    if (IsTupleInput(input)) {
      GetUnfoldInput(input, unfold_nodes);
    } else {
      unfold_nodes->push_back(input);
    }
  }
  if (unfold_nodes->size() + 1 > inputs.size()) {
    for (size_t idx = 0; idx < unfold_nodes->size(); ++idx) {
      unfold_nodes_to_index->insert({unfold_nodes->at(idx), idx});
    }
    return true;
  }
  return false;
}

void ProcessNestedTuple(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                        const std::vector<AnfNodePtr> &unfold_nodes,
                        const std::unordered_map<AnfNodePtr, size_t> &unfold_nodes_to_index) {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(node);
  std::vector<AnfNodePtr> unfold_make_tuple_inputs{NewValueNode(std::make_shared<Primitive>(kMakeTupleOpName))};
  unfold_make_tuple_inputs.insert(unfold_make_tuple_inputs.end(), unfold_nodes.begin(), unfold_nodes.end());
  auto new_make_tuple_node = func_graph->NewCNode(unfold_make_tuple_inputs);
  std::vector<AbstractBasePtr> abstract_list;
  for (size_t idx = 1; idx < unfold_make_tuple_inputs.size(); ++idx) {
    auto input_node = unfold_make_tuple_inputs.at(idx);
    MS_EXCEPTION_IF_NULL(input_node);
    (void)abstract_list.emplace_back(input_node->abstract());
  }
  new_make_tuple_node->set_abstract(std::make_shared<abstract::AbstractTuple>(abstract_list));
  FuncGraphManagerPtr manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  const auto &users = manager->node_users();
  auto iter = users.find(node);
  if (iter != users.end()) {
    for (auto user : iter->second) {
      auto user_node = user.first;
      MS_EXCEPTION_IF_NULL(user_node);
      // Only process nested maketuple node connected with tuplegetitem.
      if (!IsPrimitiveCNode(user_node, prim::kPrimTupleGetItem)) {
        continue;
      }
      auto &user_node_abs = user_node->abstract();
      MS_EXCEPTION_IF_NULL(user_node_abs);
      if (user_node_abs->isa<abstract::AbstractSequence>()) {
        ProcessFoldTupleGetitem(func_graph, manager, user_node, unfold_nodes_to_index, new_make_tuple_node);
      } else if (!ReplaceTupleGetitemNode(unfold_nodes_to_index, new_make_tuple_node, user_node)) {
        MS_LOG(ERROR) << "Real node is not in maketuple node.";
        continue;
      }
    }
  } else {
    MS_LOG(INFO) << "Maketuple node: " << node->fullname_with_scope() << " has not been used by other node.";
  }
}
}  // namespace

const BaseRef UnfoldNestedTuple::DefinePattern() const {
  VarPtr Xs = std::make_shared<SeqVar>();
  return VectorRef({prim::kPrimMakeTuple, Xs});
}

const AnfNodePtr UnfoldNestedTuple::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                            const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(node);
  std::vector<AnfNodePtr> unfold_nodes;
  std::unordered_map<AnfNodePtr, size_t> unfold_nodes_to_index;
  if (IsNestedTuple(node, &unfold_nodes, &unfold_nodes_to_index)) {
    ProcessNestedTuple(func_graph, node, unfold_nodes, unfold_nodes_to_index);
  }
  return nullptr;
}
}  // namespace opt
}  // namespace mindspore
