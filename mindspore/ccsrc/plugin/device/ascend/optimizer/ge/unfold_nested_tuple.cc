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

#include <algorithm>
#include <map>
#include <memory>
#include <vector>
#include <utility>
#include "ops/sequence_ops.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace opt {
namespace {
bool IsNestedTuple(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  if (IsPrimitiveCNode(node, prim::kPrimMakeTuple)) {
    return false;
  }
  MS_EXCEPTION_IF_NULL(node);
  auto abs = node->abstract();
  MS_EXCEPTION_IF_NULL(abs);
  if (!abs->isa<abstract::AbstractTuple>()) {
    return false;
  }
  auto abs_tuple = abs->cast<abstract::AbstractTuplePtr>();
  MS_EXCEPTION_IF_NULL(abs_tuple);
  for (const auto element : abs_tuple->elements()) {
    MS_EXCEPTION_IF_NULL(element);
    if (element->isa<abstract::AbstractTuple>()) {
      return true;
    }
  }
  return false;
}

size_t GetUnfoldInedx(int64_t origin_index, const std::map<size_t, size_t> &element_index_to_size) {
  size_t begin_idx = 0;
  std::for_each(element_index_to_size.begin(), element_index_to_size.end(),
                [&begin_idx, &origin_index](const std::pair<size_t, size_t> &nums_pair) {
                  if (nums_pair.first < LongToSize(origin_index)) {
                    begin_idx += nums_pair.second;
                  }
                });
  return begin_idx;
}

AnfNodePtr UnfoldNestedOutputNode(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                  std::map<size_t, size_t> *element_index_to_size) {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(element_index_to_size);
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  const auto &inputs = cnode->inputs();
  AnfNodePtr new_node = func_graph->NewCNode(inputs);
  std::vector<AbstractBasePtr> unfold_abs_elements;
  auto abs = node->abstract();
  MS_EXCEPTION_IF_NULL(abs);
  if (!abs->isa<abstract::AbstractTuple>()) {
    MS_LOG(ERROR) << "Node: " << node->fullname_with_scope() << "'s output is not a tuple.";
    return nullptr;
  }
  auto abs_tuple = abs->cast<abstract::AbstractTuplePtr>();
  MS_EXCEPTION_IF_NULL(abs_tuple);
  // only unfold the outer-most tuple, the pass will be called recursively.
  auto tuple_elements = abs_tuple->elements();
  for (size_t i = 0; i < tuple_elements.size(); ++i) {
    auto tuple_element = tuple_elements[i];
    if (tuple_element->isa<abstract::AbstractTuple>()) {
      auto abs_tuple_1 = tuple_element->cast<abstract::AbstractTuplePtr>();
      MS_EXCEPTION_IF_NULL(abs_tuple_1);
      auto tuple_elements_1 = abs_tuple_1->elements();
      unfold_abs_elements.insert(unfold_abs_elements.end(), tuple_elements_1.begin(), tuple_elements_1.end());
      element_index_to_size->insert({i, tuple_elements_1.size()});
    } else {
      unfold_abs_elements.push_back(tuple_element);
      element_index_to_size->insert({i, 1});
    }
  }
  new_node->set_abstract(std::make_shared<abstract::AbstractTuple>(unfold_abs_elements));
  return new_node;
}

void ProcessSucceedTupleGetItem(const FuncGraphPtr &func_graph, const AnfNodePtr &new_node, const AnfNodePtr &user_node,
                                const std::map<size_t, size_t> &element_index_to_size, int64_t tuplegetitem_idx) {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(new_node);
  MS_EXCEPTION_IF_NULL(user_node);
  FuncGraphManagerPtr manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  auto user_cnode = user_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(user_cnode);
  auto abs = user_node->abstract();

  MS_EXCEPTION_IF_NULL(abs);
  if (!abs->isa<abstract::AbstractTuple>()) {
    size_t unfold_idx = GetUnfoldInedx(tuplegetitem_idx, element_index_to_size);
    if (unfold_idx == LongToSize(tuplegetitem_idx)) {
      MS_LOG(DEBUG) << "The unfold index of TupleGetItem is same as the origin index.";
      return;
    }
    auto new_axis_node = NewValueNode(SizeToLong(unfold_idx));
    user_cnode->set_input(kRealInputNodeIndexInTupleGetItem, new_axis_node);
  } else {
    auto abs_tuple = abs->cast<abstract::AbstractTuplePtr>();
    MS_EXCEPTION_IF_NULL(abs_tuple);
    size_t unfold_begin_idx = GetUnfoldInedx(tuplegetitem_idx, element_index_to_size);
    std::vector<AnfNodePtr> unfold_tuplegetitem_nodes{NewValueNode(std::make_shared<Primitive>(kMakeTupleOpName))};
    for (const auto &element : abs_tuple->elements()) {
      std::vector<AnfNodePtr> tuplegetitem_node_inputs{NewValueNode(std::make_shared<Primitive>(kTupleGetItemOpName))};
      tuplegetitem_node_inputs.push_back(new_node);
      auto new_axis_node = NewValueNode(SizeToLong(unfold_begin_idx));
      ++unfold_begin_idx;
      tuplegetitem_node_inputs.push_back(new_axis_node);
      AnfNodePtr unfold_tuplegetitem_node = func_graph->NewCNode(tuplegetitem_node_inputs);
      unfold_tuplegetitem_node->set_abstract(element);
      unfold_tuplegetitem_nodes.push_back(unfold_tuplegetitem_node);
    }
    AnfNodePtr new_maketuple_node = func_graph->NewCNode(unfold_tuplegetitem_nodes);
    new_maketuple_node->set_abstract(abs);
    manager->Replace(user_node, new_maketuple_node);
    return;
  }
}

void ProcessSucceedNode(const FuncGraphPtr &func_graph, const AnfNodePtr &node, const AnfNodePtr &new_node,
                        const std::map<size_t, size_t> &element_index_to_size) {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(new_node);
  FuncGraphManagerPtr manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  auto &users = manager->node_users();
  auto iter = users.find(node);
  if (iter == users.end()) {
    return;
  }
  for (auto &user : iter->second) {
    auto user_node = user.first;
    if (!user_node) {
      return;
    }
    if (IsPrimitiveCNode(user_node, prim::kPrimTupleGetItem)) {
      auto user_cnode = user_node->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(user_cnode);
      auto idx_node = user_cnode->input(kInputNodeOutputIndexInTupleGetItem);
      auto tuplegetitem_idx = AnfUtils::GetIntValue(idx_node);
      ProcessSucceedTupleGetItem(func_graph, new_node, user_node, element_index_to_size, tuplegetitem_idx);
    }
  }
}
}  // namespace

const BaseRef UnfoldNestedTuple::DefinePattern() const {
  VarPtr V = std::make_shared<CondVar>(UnVisited);
  VarPtr Xs = std::make_shared<SeqVar>();
  return VectorRef({V, Xs});
}

const AnfNodePtr UnfoldNestedTuple::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                            const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(node);
  if (!node->isa<CNode>() || !IsNestedTuple(node)) {
    return nullptr;
  }
  common::AnfAlgo::SetNodeAttr(kAttrVisited, MakeValue(true), node);
  std::map<size_t, size_t> element_index_to_size;
  AnfNodePtr new_node = UnfoldNestedOutputNode(func_graph, node, &element_index_to_size);
  ProcessSucceedNode(func_graph, node, new_node, element_index_to_size);
  FuncGraphManagerPtr manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  manager->Replace(node, new_node);
  return nullptr;
}
}  // namespace opt
}  // namespace mindspore
