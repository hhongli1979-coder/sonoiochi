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
#include "frontend/optimizer/irpass/env_item_eliminate.h"
#include "ir/func_graph_cloner.h"
#include "ir/pattern_matcher.h"
#include "frontend/operator/ops.h"
#include "frontend/optimizer/irpass.h"

namespace mindspore {
namespace opt {
namespace irpass {
namespace internal {
bool IsCallNode(const CNodePtr &cnode) {
  MS_EXCEPTION_IF_NULL(cnode);
  if (cnode->size() < 1) {
    return false;
  }
  auto input0 = cnode->input(0);
  if (IsValueNode<FuncGraph>(input0)) {
    return true;
  }
  if (input0->isa<CNode>()) {
    return true;
  }
  return false;
}

CNodePtr GetReturnOfGraph(const AnfNodePtr &node) {
  if (!IsValueNode<FuncGraph>(node)) {
    MS_LOG(EXCEPTION) << "node:" << node->DebugString() << " is not a func graph value node.";
  }
  auto func_graph = node->cast<ValueNodePtr>()->value()->cast<FuncGraphPtr>();
  return func_graph->get_return();
}

int64_t GetTupleItemOutIndex(std::vector<CNodePtr> *path) {
  // if 3 make_tuple but 2 tuple_get_item here, we considered the outer make_tuple's first output as the input of next
  // node.
  if (path->empty()) {
    return -1;
  }
  auto stack_top = path->back();
  if (!IsPrimitiveCNode(stack_top, prim::kPrimTupleGetItem)) {
    return -1;
  }
  return GetValue<int64_t>(stack_top->input(2)->cast<ValueNodePtr>()->value());
}

using ANF_PATH = std::vector<AnfNodePtr>;
using ANF_PATH_PTR = std::shared_ptr<ANF_PATH>;
void GetDataPaths(const AnfNodePtr &node, std::shared_ptr<std::vector<ANF_PATH_PTR>> paths, ANF_PATH_PTR full_path,
                  std::vector<CNodePtr> *stack) {
  full_path->push_back(node);
  MS_LOG_INFO << "node:" << node->DebugString();
  if (IsValueNode<FuncGraph>(node)) {
    if (stack->empty()) {
      MS_LOG(EXCEPTION) << "Path stack is empty!";
    }
    if (!IsCallNode(stack->back())) {
      MS_LOG(EXCEPTION) << "Stack top should be call,but is " << stack->back()->DebugString();
    }
    stack->pop_back();
    auto return_node = GetReturnOfGraph(node);
    return GetDataPaths(return_node->input(1), paths, full_path, stack);
  }
  if (!node->isa<CNode>()) {
    paths->push_back(full_path);
    return;
  }
  auto cnode = node->cast<CNodePtr>();
  if (IsPrimitiveCNode(cnode, prim::kPrimDepend)) {
    return GetDataPaths(cnode->input(1), paths, full_path, stack);
  }
  if (IsPrimitiveCNode(cnode, prim::kPrimTupleGetItem)) {
    stack->push_back(cnode);
    return GetDataPaths(cnode->input(1), paths, full_path, stack);
  }
  if (IsPrimitiveCNode(cnode, prim::kPrimMakeTuple)) {
    // output_idx must be 0.
    auto output_index = GetTupleItemOutIndex(stack);
    // if output_index is -1, the node is single output
    if (output_index < 0) {
      MS_LOG(EXCEPTION) << "Can't find match tuple_getitem of make_tuple:" << cnode->DebugString();
    }
    if (output_index >= SizeToLong(cnode->inputs().size() - 1)) {
      MS_LOG(EXCEPTION) << "output_index:" << output_index << "out of range:" << cnode->inputs().size() - 1;
    }
    // pop tuple getitem
    stack->pop_back();
    return GetDataPaths(cnode->input(output_index + 1), paths, full_path, stack);
  }
  if (IsPrimitiveCNode(cnode, prim::kPrimSwitch)) {
    auto copy_stack = std::vector<CNodePtr>(stack->begin(), stack->end());
    auto copy_path = std::make_shared<ANF_PATH>(full_path->begin(), full_path->end());
    GetDataPaths(cnode->input(2), paths, full_path, stack);
    GetDataPaths(cnode->input(3), paths, copy_path, &copy_stack);
    return;
  }
  if (IsCallNode(cnode)) {
    stack->push_back(cnode);
    return GetDataPaths(cnode->input(0), paths, full_path, stack);
  }
  paths->push_back(full_path);
}

// size_t GetInputIndex(const AnfNodePtr &origin_input, const CNodePtr &node) {
//  MS_EXCEPTION_IF_NULL(origin_input);
//  MS_EXCEPTION_IF_NULL(node);
//  bool input_exist = false;
//  auto &inputs = node->inputs();
//  size_t i = 0;
//  for (; i < inputs.size(); i++) {
//    if (inputs[i] == origin_input) {
//      input_exist = true;
//      break;
//    }
//  }
//  if (!input_exist) {
//    DumpIR("input_no_exist.ir", node->func_graph());
//    MS_LOG(EXCEPTION) << "Can't find orgin_input:" << origin_input->DebugString()
//                      << "in the inputs of node:" << node->DebugString();
//  }
//  return i;
//}

FuncGraphPtr EnvGetitemTransform::operator()(const FuncGraphPtr &fg, const SymbolicKeyInstancePtr &key,
                                             const AnfNodePtr &default_node) {
  if (cache_.find(fg) == cache_.end()) {
    cache_[fg] = {};
  }

  auto &cache = cache_[fg];
  auto hash_key = std::make_pair(key, default_node);
  if (cache.find(hash_key) == cache.end()) {
    std::ostringstream ss("env", std::ostringstream::app);
    if (key->node() != nullptr) {
      ss << key->node()->ToString();
    }

    auto new_fg = TransformableClone(fg, std::make_shared<TraceTransform>(ss.str()));
    auto env = new_fg->output();
    while (IsPrimitiveCNode(env, prim::kPrimEnvSetItem)) {
      // {prim::kPrimEnvSetItem, env, symbolickey, value}
      auto &inputs = env->cast<CNodePtr>()->inputs();
      if (inputs.size() != 4) {
        MS_LOG(WARNING) << "Input size should be 4";
        return nullptr;
      }
      if (!IsValueNode<SymbolicKeyInstance>(inputs[2])) {
        MS_LOG(DEBUG) << "Input 2 is not a SymbolicKeyInstance?";
        return nullptr;
      }

      env = inputs[1];
      auto value = inputs[3];
      auto key2 = GetValueNode<SymbolicKeyInstancePtr>(inputs[2]);
      if (*key2 == *key) {
        new_fg->set_output(value);
        cache[hash_key] = new_fg;
        cache_[fg] = cache;
        return new_fg;
      }
    }
    new_fg->set_output(new_fg->NewCNode({NewValueNode(prim::kPrimEnvGetItem), env, NewValueNode(key), default_node}));
    cache[hash_key] = new_fg;
  }

  return cache[hash_key];
}

FuncGraphPtr EnvGetitemTransformACrossGraph::operator()(const FuncGraphPtr &fg, const SymbolicKeyInstancePtr &key,
                                                        const AnfNodePtr &default_node) {
  if (cache_.find(fg) == cache_.end()) {
    cache_[fg] = {};
  }

  auto &cache = cache_[fg];
  auto hash_key = std::make_pair(key, default_node);
  if (cache.find(hash_key) == cache.end()) {
    std::ostringstream ss("env", std::ostringstream::app);
    if (key->node() != nullptr) {
      ss << key->node()->ToString();
    }

    auto new_fg_outer = TransformableClone(fg, std::make_shared<TraceTransform>(ss.str()));
    auto output_outer = new_fg_outer->output();
    if (!IsValueNode<FuncGraph>(output_outer)) {
      MS_LOG(WARNING) << "Output of outer graph should be a func_graph";
      return nullptr;
    }
    auto fg_inner = GetValueNode<FuncGraphPtr>(output_outer);
    auto new_fg = TransformableClone(fg_inner, std::make_shared<TraceTransform>(ss.str()));
    new_fg_outer->set_output(NewValueNode(new_fg));

    auto env = new_fg->output();
    while (IsPrimitiveCNode(env, prim::kPrimEnvSetItem)) {
      // {prim::kPrimEnvSetItem, env, symbolickey, value}
      auto &inputs = env->cast<CNodePtr>()->inputs();
      if (inputs.size() != 4) {
        MS_LOG(WARNING) << "Input size should be 4";
        return nullptr;
      }
      if (!IsValueNode<SymbolicKeyInstance>(inputs[2])) {
        MS_LOG(DEBUG) << "Input 2 is not a SymbolicKeyInstance?";
        return nullptr;
      }

      env = inputs[1];
      auto value = inputs[3];
      auto key2 = GetValueNode<SymbolicKeyInstancePtr>(inputs[2]);
      if (*key2 == *key) {
        new_fg->set_output(value);
        cache[hash_key] = new_fg_outer;
        return new_fg_outer;
      }
    }
    new_fg->set_output(new_fg->NewCNode({NewValueNode(prim::kPrimEnvGetItem), env, NewValueNode(key), default_node}));
    cache[hash_key] = new_fg_outer;
  }

  return cache[hash_key];
}
}  // namespace internal

AnfNodePtr NewEnvGetItem::operator()(const OptimizerPtr &, const AnfNodePtr &node) {
  PatternNode c1, c2, y;
  MATCH_REPLACE_IF(node, PPrimitive(prim::kPrimEnvGetItem, c1, c2, y), y,
                   (IsValueNode<EnvInstance>(c1.GetNode(node)) && IsVNode(c2.GetNode(node)) &&
                    (GetValueNode<EnvInstancePtr>(c1.GetNode(node)))->Len() == 0));
  return nullptr;
}

AnfNodePtr AddEnvGetItem::operator()(const OptimizerPtr &, const AnfNodePtr &node) {
  is_match_ = false;
  auto IsAddCNode = [](const AnfNodePtr &node) -> bool {
    return IsPrimitiveCNode(node, prim::kPrimEnvAdd) && node->cast<CNodePtr>()->size() == 3;
  };
  AnfVisitor::Match(prim::kPrimEnvGetItem, {IsAddCNode, IsVNode, IsNode})(node);

  if (!is_match_ || node->func_graph() == nullptr) {
    return nullptr;
  }

  // {prim::kPrimEnvGetItem, {...}, C, Z}
  auto cnode = node->cast<CNodePtr>();
  auto inp1 = cnode->input(1)->cast<CNodePtr>();
  auto c = cnode->input(2);
  auto z = cnode->input(3);

  // {prim::kPrimEnvAdd, X, Y}
  auto x = inp1->input(1);
  auto y = inp1->input(2);

  auto fg = node->func_graph();
  auto xcz = fg->NewCNode({NewValueNode(prim::kPrimEnvGetItem), x, c, z});
  auto ycz = fg->NewCNode({NewValueNode(prim::kPrimEnvGetItem), y, c, z});

  return fg->NewCNode({NewValueNode(PrimHyperAdd_), xcz, ycz});
}

AnfNodePtr EnvGetSetItem::operator()(const OptimizerPtr &, const AnfNodePtr &node) {
  is_match_ = false;
  auto IsSetCNode = [](const AnfNodePtr &node) -> bool {
    if (!IsPrimitiveCNode(node, prim::kPrimEnvSetItem)) {
      return false;
    }

    // {prim::kPrimEnvSetItem, X, C1, Y}
    auto &inputs = node->cast<CNodePtr>()->inputs();
    if (inputs.size() != 4) {
      return false;
    }

    return IsValueNode<SymbolicKeyInstance>(inputs[2]);
  };
  AnfVisitor::Match(prim::kPrimEnvGetItem, {IsSetCNode, IsValueNode<SymbolicKeyInstance>, IsNode})(node);

  if (!is_match_ || node->func_graph() == nullptr) {
    return nullptr;
  }

  // {prim::kPrimEnvGetItem, {...}, C2, Z}
  auto cnode = node->cast<CNodePtr>();
  auto inp1 = cnode->input(1)->cast<CNodePtr>();
  auto key2 = cnode->input(2);
  auto c2 = GetValueNode<SymbolicKeyInstancePtr>(key2);
  auto default_v = cnode->input(3);

  // {prim::kPrimEnvSetItem, X, C1, Y}
  auto env = inp1->input(1);
  auto c1 = GetValueNode<SymbolicKeyInstancePtr>(inp1->input(2));
  auto last_set = inp1->input(3);

  if (*c1 == *c2) {
    return last_set;
  }

  while (IsPrimitiveCNode(env, prim::kPrimEnvSetItem)) {
    // {prim::kPrimEnvSetItem, env, symbolickey, value}
    auto &inputs = env->cast<CNodePtr>()->inputs();
    if (inputs.size() != 4) {
      MS_LOG(WARNING) << "Input size should be 4";
      return nullptr;
    }
    if (!IsValueNode<SymbolicKeyInstance>(inputs[2])) {
      MS_LOG(DEBUG) << "Input 2 is not a SymbolicKeyInstance?";
      return nullptr;
    }

    env = inputs[1];
    last_set = inputs[3];
    auto symbolic_c1 = GetValueNode<SymbolicKeyInstancePtr>(inputs[2]);
    if (*symbolic_c1 == *c2) {
      return last_set;
    }
  }

  return node->func_graph()->NewCNode({NewValueNode(prim::kPrimEnvGetItem), env, key2, default_v});
}

AnfNodePtr EraseAllEnvSetItem::operator()(const OptimizerPtr &, const AnfNodePtr &node) {
  is_match_ = false;
  AnfVisitor::Match(prim::kPrimEnvSetItem, {IsNode, IsValueNode<SymbolicKeyInstance>, IsNode})(node);
  MS_LOG(INFO) << "Try to erase:" << node->DebugString();
  if (!is_match_ || node->func_graph() == nullptr) {
    return nullptr;
  }
  MS_LOG(INFO) << "Erase redudunt env_setitem:" << node->DebugString();
  return node->cast<CNodePtr>()->input(3);
}

AnfNodePtr EnvGetItemEliminater::operator()(const OptimizerPtr &optimizer, const AnfNodePtr &node) {
  AnfNodePtr new_node;
  for (auto &eliminater : eliminaters_) {
    new_node = (*eliminater)(optimizer, node);
    if (new_node != nullptr) {
      return new_node;
    }
  }
  return nullptr;
}

// size_t EnvSetCount(const AnfNodePtr &first_env_set) {
//  auto cur_env_set = first_env_set;
//  size_t count = 0;
//  while (IsPrimitiveCNode(cur_env_set, prim::kPrimEnvSetItem)) {
//    cur_env_set = cur_env_set->cast<CNodePtr>()->input(1);
//    count++;
//  }
//  return count;
//}

AnfNodePtr GetEnvSetInList(const AnfNodePtr &first_env_set, const SymbolicKeyInstancePtr &key) {
  auto env_set = first_env_set;
  while (IsPrimitiveCNode(env_set, prim::kPrimEnvSetItem)) {
    // {prim::kPrimEnvSetItem, env, symbolickey, value}
    auto &inputs = env_set->cast<CNodePtr>()->inputs();
    if (inputs.size() != 4) {
      MS_LOG(EXCEPTION) << "Input size should be 4,node:" << env_set->DebugString();
    }
    if (!IsValueNode<SymbolicKeyInstance>(inputs[2])) {
      MS_LOG(EXCEPTION) << "Input 2 is not a SymbolicKeyInstance,node:" << env_set->DebugString();
    }
    auto key2 = GetValueNode<SymbolicKeyInstancePtr>(inputs[2]);
    if (*key2 == *key) {
      return env_set;
    }
    // if can't match the key, check input[1]
    env_set = inputs[1];
  }
  return nullptr;
}

// int64_t SetGraphOutput(const CNodePtr &after_node, const AnfNodePtr &env_set, const SymbolicKeyInstancePtr &key) {
//  if (!IsPrimitiveCNode(after_node, prim::kPrimMakeTuple)) {
//    MS_LOG(EXCEPTION) << "Current process can only handle the situation that after is make_tuple,but after is :"
//                      << after_node->DebugString();
//  }
//  if (!IsPrimitiveCNode(env_set, prim::kPrimEnvSetItem)) {
//    MS_LOG(EXCEPTION) << "Expect env_setitem,but node is:" << env_set->DebugString();
//  }
//  auto env_set_count = EnvSetCount(env_set);
//  if (env_set_count == 1) {
//    // don't change anything of env_getitem
//    auto env_value = env_set->cast<CNodePtr>()->input(3);
//    after_node->set_input(1, env_value);
//    return 0;
//  }
//  auto to_repace_env_set = GetEnvSetByKey(after_node, env_set, key);
//  // pull out matched env_set as the new input of make_tuple
//  auto make_tuple_inputs = after_node->inputs();
//  auto env_set_cnode = to_repace_env_set.first->cast<CNodePtr>();
//  MS_EXCEPTION_IF_NULL(env_set_cnode);
//  make_tuple_inputs.push_back(env_set_cnode->input(3));
//  after_node->set_inputs(make_tuple_inputs);
//  // delete the matched env_set
//  auto env_set_cnode_after = to_repace_env_set.second->cast<CNodePtr>();
//  MS_EXCEPTION_IF_NULL(env_set_cnode_after);
//  size_t env_trans_input_idx = 1;
//  env_set_cnode_after->set_input(env_trans_input_idx, env_set_cnode);
//  return make_tuple_inputs.size() - 1;
//}

// int64_t EnvGetItemMoveForward::MoveForward(const std::pair<AnfNodePtr, AnfNodePtr> &real_node_pair,
//                                           const SymbolicKeyInstancePtr &key, const AnfNodePtr &default_node) {
//  auto hash_key = std::make_pair(key, default_node);
//  std::ostringstream ss("env", std::ostringstream::app);
//  if (key->node() != nullptr) {
//    ss << key->node()->ToString();
//  }
//  auto after_node = real_node_pair.second->cast<CNodePtr>();
//  MS_EXCEPTION_IF_NULL(after_node);
//  auto env = real_node_pair.first->cast<CNodePtr>();
//  MS_EXCEPTION_IF_NULL(env);
//  if (after_node->func_graph() == env->func_graph()) {
//    return -1;
//  }
//  return SetGraphOutput(after_node, env, key);
//}

int64_t GetEnvSetInGraphOutput(const AnfNodePtr &env_set, const SymbolicKeyInstancePtr &key) {
  const auto &fg = env_set->func_graph();
  const auto &output = fg->output();
  if (!IsPrimitiveCNode(output, prim::kPrimMakeTuple)) {
    MS_LOG(EXCEPTION) << "the func graph of env_set:" << env_set->DebugString() << " output is not make_tuple,but is "
                      << output->DebugString();
  }
  const auto &make_tuple = output->cast<CNodePtr>();
  auto &make_tuple_inputs = make_tuple->inputs();
  for (size_t i = 1; i < make_tuple_inputs.size(); i++) {
    if (!IsPrimitiveCNode(make_tuple_inputs[i], prim::kPrimEnvSetItem)) {
      continue;
    }
    const auto &env_set_i = make_tuple_inputs[i]->cast<CNodePtr>();
    if (*GetValueNode<SymbolicKeyInstancePtr>(env_set_i->input(2)) == *key) {
      return i - 1;
    }
  }
  return -1;
}

int64_t PushBackEnvSetToGraphOutput(const AnfNodePtr &env_set, const FuncGraphPtr &fg,
                                    const FuncGraphManagerPtr &manager) {
  const auto &output = fg->output();
  auto make_tuple = output->cast<CNodePtr>();
  auto new_inputs = make_tuple->inputs();
  new_inputs.push_back(env_set);
  manager->Replace(make_tuple, fg->NewCNode(new_inputs));
  auto input_idx = new_inputs.size() - 1;
  // make tuple output index is input index - 1
  auto output_idx = input_idx - 1;
  return output_idx;
}

int64_t AddEnvSet(const AnfNodePtr &env_set, const SymbolicKeyInstancePtr &key, const AnfNodePtr &default_v) {
  MS_LOG(INFO) << "Add new env_set for key:" << key->ToString();
  const auto &fg = env_set->func_graph();
  const auto &manager = fg->manager();
  if (!IsPrimitiveCNode(default_v, prim::kPrimZerosLike)) {
    MS_LOG(EXCEPTION) << "Unexpected default_v:" << default_v->DebugString();
  }
  // Recreate default_v to avoid free variables.
  auto new_default_v = fg->NewCNode(default_v->cast<CNodePtr>()->inputs());
  std::vector<AnfNodePtr> new_env_set_inputs = {NewValueNode(prim::kPrimEnvSetItem), NewValueNode(newenv),
                                                NewValueNode(key), new_default_v};
  auto new_env_set = fg->NewCNode(new_env_set_inputs);
  MS_LOG(INFO) << "Add new env_set:" << new_env_set->DebugString();
  return PushBackEnvSetToGraphOutput(new_env_set, fg, manager);
}

int64_t MoveEnvSet(const AnfNodePtr &env_set) {
  const auto &fg = env_set->func_graph();
  const auto &manager = fg->manager();
  // delete the env_set in list
  manager->Replace(env_set, env_set->cast<CNodePtr>()->input(1));
  // add the env_set to the inputs of make_tuple
  env_set->cast<CNodePtr>()->set_input(1, NewValueNode(newenv));
  return PushBackEnvSetToGraphOutput(env_set, fg, manager);
}

int64_t MoveEnvSetToMakeTupleInput(const AnfNodePtr &env_set, const SymbolicKeyInstancePtr &key,
                                   const AnfNodePtr &default_v) {
  if (!IsPrimitiveCNode(env_set, prim::kPrimEnvSetItem)) {
    // env_get item input1 maybe a EnvInstance, which is a value node
    return -1;
  }
  auto env_set_cnode = env_set->cast<CNodePtr>();
  auto env_set_key = GetValueNode<SymbolicKeyInstancePtr>(env_set_cnode->input(2));
  // if can get env_set directly in same graph or not same graph, no need move the env_set to the input of make_tuple.
  //  if (*env_set_key == *key) {
  //    return -1;
  //  }
  // if env_set find in make_tuple of grah output.
  auto matched_env_idx = GetEnvSetInGraphOutput(env_set, key);
  if (matched_env_idx != -1) {
    return matched_env_idx;
  }
  // if env_set key can find in env_set lists,move the env_set to the input of make_tuple.
  auto matched_env_set_in_list = GetEnvSetInList(env_set, key);
  if (matched_env_set_in_list != nullptr) {
    return MoveEnvSet(env_set);
  }
  MS_LOG(INFO) << "Can't find matched env_set, first_env_set:" << env_set->DebugString() << ",key:" << key->ToString();
  // replace env_getitem with default node.
  return AddEnvSet(env_set, key, default_v);
}

AnfNodePtr ChangeTupleGetItemIndex(const AnfNodePtr &node, int64_t index) {
  const auto &tuple_getitem = node->cast<CNodePtr>();
  auto tuple_getitem_inputs = tuple_getitem->inputs();
  tuple_getitem_inputs[2] = NewValueNode(MakeValue<int64_t>(index));
  // repalce the old tuple getitem.
  const auto &fg = tuple_getitem->func_graph();
  auto new_tuple_getitem = fg->NewCNode(tuple_getitem_inputs);
  return new_tuple_getitem;
}

std::pair<AnfNodePtr, AnfNodePtr> GetFirstTupleGetItem(const internal::ANF_PATH &path) {
  for (size_t i = 0; i < path.size(); i++) {
    if (!IsPrimitiveCNode(path[i], prim::kPrimTupleGetItem)) {
      continue;
    }
    if (i == 0) {
      MS_LOG(EXCEPTION) << "Tuple getitem can't be the first node in the path.";
    }
    return {path[i - 1], path[i]};
  }
  MS_LOG(EXCEPTION) << "Can't find first tuple getitem.";
  return {nullptr, nullptr};
}

void ReplaceTupleGetItemUser(const AnfNodePtr &first_tuple_getitem_user, const AnfNodePtr &first_tuple_getitem,
                             int64_t index) {
  auto old_index = GetValue<int64_t>((first_tuple_getitem->cast<CNodePtr>()->input(2)->cast<ValueNodePtr>()->value()));
  if (index == old_index) {
    return;
  }
  const auto &new_tuple_getitem = ChangeTupleGetItemIndex(first_tuple_getitem, index);
  auto user_inputs = first_tuple_getitem_user->cast<CNodePtr>()->inputs();

  for (size_t i = 0; i < user_inputs.size(); i++) {
    if (user_inputs[i] == first_tuple_getitem) {
      user_inputs[i] = new_tuple_getitem;
    }
  }
  auto fg = first_tuple_getitem->func_graph();
  const auto &manager = fg->manager();
  manager->Replace(first_tuple_getitem_user, fg->NewCNode(user_inputs));

  auto root_graph = *(manager->func_graphs().begin());
  DumpIR("replace_getitem_user.ir", root_graph);
}

std::pair<int64_t, bool> CalculateItemIndex(const std::unordered_map<AnfNodePtr, std::vector<int64_t>> &indexes_map,
                                            const std::vector<AnfNodePtr> &env_sets) {
  if (indexes_map.size() != 1) {
    MS_LOG(EXCEPTION) << "Error map size:" << indexes_map.size();
  }
  const auto &indexes = indexes_map.begin()->second;
  if (indexes.size() != env_sets.size()) {
    MS_LOG(EXCEPTION) << "Indexes size:" << indexes.size() << ", but env_sets size:" << env_sets.size();
  }
  bool all_index_same = true;
  int64_t same_index = indexes[0];
  for (size_t i = 1; i < indexes.size(); i++) {
    if (indexes[i] != same_index) {
      all_index_same = false;
      break;
    }
  }
  if (all_index_same) {
    return {same_index, true};
  }
  // if indexes are not same, use the max make_tuple as the same index
  size_t max_output_index = 0;
  for (size_t i = 0; i < indexes.size(); i++) {
    auto &env_set = env_sets[i];
    const auto &fg = env_set->func_graph();
    auto make_tuple = fg->output()->cast<CNodePtr>();
    const auto &make_tuple_size = make_tuple->inputs().size();
    if (make_tuple->inputs().size() > max_output_index) {
      max_output_index = make_tuple_size - 1;
    }
  }
  return {SizeToLong(max_output_index), false};
}

void BroadenMakeTuple(int64_t tuple_index, const std::vector<AnfNodePtr> &env_sets,
                      const std::vector<int64_t> &indexes) {
  size_t path_i = 0;
  if (indexes.size() != env_sets.size()) {
    MS_LOG(EXCEPTION) << "env_sets size:" << env_sets.size() << " not equal to indexes size:" << indexes.size();
  }
  for (auto &env_set : env_sets) {
    const auto &fg = env_set->func_graph();
    const auto manager = fg->manager();
    auto make_tuple = fg->output()->cast<CNodePtr>();
    auto make_tuple_inputs = make_tuple->inputs();
    auto make_tuple_size = SizeToLong(make_tuple_inputs.size());
    if (indexes[path_i] + 1 >= make_tuple_size) {
      MS_LOG(EXCEPTION) << "indexes[path_i]:" << indexes[path_i] << " >= make_tuple_size:" << make_tuple_size;
    }
    auto &broaden_node = make_tuple->input(indexes[path_i] + 1);
    for (int64_t i = make_tuple_size; i <= tuple_index + 1; i++) {
      make_tuple_inputs.push_back(broaden_node);
    }
    fg->set_output(fg->NewCNode(make_tuple_inputs));
    path_i++;
  }
}

AnfNodePtr EnvGetItemMoveForward::operator()(const OptimizerPtr &, const AnfNodePtr &node) {
  is_match_ = false;
  AnfVisitor::Match(prim::kPrimEnvGetItem, {IsNode, IsValueNode<SymbolicKeyInstance>, IsNode})(node);
  if (!is_match_) {
    return nullptr;
  }
  auto env_getitem = node->cast<CNodePtr>();
  MS_LOG(INFO) << "Env_get:===" << env_getitem->DebugString();
  std::vector<CNodePtr> stack;
  auto paths = std::make_shared<std::vector<internal::ANF_PATH_PTR>>();
  internal::GetDataPaths(env_getitem->input(1), paths, std::make_shared<internal::ANF_PATH>(1, env_getitem), &stack);
  // if path is not empty, it remarkes there is a J in path, so can't move forward the env_getitem.
  if (!stack.empty()) {
    return nullptr;
  }
  // {prim::kPrimEnvGetItem, {...}, C, Y}
  auto key = GetValueNode<SymbolicKeyInstancePtr>(env_getitem->input(2));
  auto default_v = env_getitem->input(3);
  //  std::vector<std::pair<AnfNodePtr, int64_t>> tuple_getitem_expect_index;
  std::unordered_map<AnfNodePtr, std::vector<int64_t>> tuple_getitem_expect_indexes_;
  AnfNodePtr first_tuple_getitem_user = nullptr;
  AnfNodePtr first_tuple_getitem = nullptr;
  auto env_sets = std::vector<AnfNodePtr>();
  for (auto &path : *paths) {
    auto &env_set = path->back();
    MS_LOG_INFO << "env_set:" << env_set->DebugString();
    if (!IsPrimitiveCNode(env_set, prim::kPrimEnvSetItem)) {
      continue;
    }
    if (env_set->func_graph() == env_getitem->func_graph()) {
      continue;
    }
    const auto &first_tuple_getitem_and_user = GetFirstTupleGetItem(*path);
    if (first_tuple_getitem_and_user.first == nullptr) {
      continue;
    }
    env_sets.push_back(env_set);
    first_tuple_getitem = first_tuple_getitem_and_user.second;
    MS_LOG(INFO) << "Start move env set.";
    auto env_set_out_idx = MoveEnvSetToMakeTupleInput(env_set, key, default_v);
    MS_LOG(INFO) << "End move env set.";
    // if env_set have been moved before, and matched the index with tuple getitem.
    //    if(env_set_out_idx == -1) {
    //      continue;
    //    }
    // ReplaceTupleGetItemUser(first_tuple_getitem_user, first_tuple_getitem, env_set_out_idx);
    MS_LOG_INFO << "env_set_out_idx:" << env_set_out_idx;
    auto it = tuple_getitem_expect_indexes_.find(first_tuple_getitem);
    if (it == tuple_getitem_expect_indexes_.end()) {
      if (!tuple_getitem_expect_indexes_.empty()) {
        MS_LOG(EXCEPTION) << "First tuple_getitem:" << tuple_getitem_expect_indexes_.begin()->first->DebugString()
                          << ",but got another tuple_getitem:" << first_tuple_getitem->DebugString();
      }
      tuple_getitem_expect_indexes_[first_tuple_getitem] = {env_set_out_idx};
      first_tuple_getitem_user = first_tuple_getitem_and_user.first;
      continue;
    }
    if (first_tuple_getitem_and_user.first != first_tuple_getitem_user) {
      MS_LOG(EXCEPTION) << "First tuple getitem user:" << first_tuple_getitem_user->DebugString()
                        << ",now got a different one:" << first_tuple_getitem_and_user.first->DebugString();
    }
    it->second.push_back(env_set_out_idx);
  }
  if (env_sets.empty()) {
    return nullptr;
  }
  MS_LOG(INFO) << "Start cal item index.";
  const auto &cal_result = CalculateItemIndex(tuple_getitem_expect_indexes_, env_sets);
  int64_t tuple_index = cal_result.first;
  MS_LOG(INFO) << "tuple_index:" << tuple_index;
  if (!cal_result.second) {
    BroadenMakeTuple(tuple_index, env_sets, tuple_getitem_expect_indexes_.begin()->second);
  }
  MS_LOG(INFO) << "Start replace tuple getitem.";
  ReplaceTupleGetItemUser(first_tuple_getitem_user, first_tuple_getitem, tuple_index);
  MS_LOG(INFO) << "End replace tuple getitem.";
  //  // change the index of tuple get item
  //  for (auto &pair : tuple_getitem_expect_index) {
  //    // env_get and env_set in one graph, tuple_getitem maybe null.
  //    if (pair.first == nullptr) {
  //      continue;
  //    }
  //    // if env_set have been moved before, and matched the index with tuple getitem.
  //    if (pair.second == -1) {
  //      continue;
  //    }
  //    const auto &fg = pair.first->func_graph();
  //    const auto &manager = fg->manager();
  //    auto it = tuple_getitem_cache_.find(pair.first);
  //    if (it != tuple_getitem_cache_.end()) {
  //      if (it->second == pair.second) {
  //        continue;
  //      }
  //      const auto &new_tuple_getitem = ChangeTupleGetItemIndex(pair.first, pair.second);
  //      MS_LOG(DEBUG) << "Tuple getitem" << pair.first->DebugString()
  //                    << " has been set before and try to set a different index."
  //                    << "Old index:" << it->second << ",new index:" << pair.second;
  //    }
  //    const auto &new_tuple_getitem = ChangeTupleGetItemIndex(pair.first, pair.second);
  //    tuple_getitem_cache_[new_tuple_getitem] = pair.second;
  //    manager->Replace(pair.first, new_tuple_getitem);
  //  }
  return nullptr;
}

AnfNodePtr IncorporateEnvGetEnvSet::operator()(const OptimizerPtr &, const AnfNodePtr &node) {
  is_match_ = false;
  AnfVisitor::Match(prim::kPrimEnvGetItem, {IsNode, IsValueNode<SymbolicKeyInstance>, IsNode})(node);
  if (!is_match_) {
    return nullptr;
  }
  // {prim::kPrimEnvGetItem, {...}, C, Y}
  auto env_getitem = node->cast<CNodePtr>();
  // use the default value of env_getitem if input1 is EnvInstance.
  if (IsValueNode<EnvInstance>(env_getitem->input(1))) {
    return env_getitem->input(3);
  }
  MS_LOG(INFO) << "IncorporateEnvGetEnvSet env_get:===" << env_getitem->DebugString();
  std::vector<CNodePtr> stack;
  auto paths = std::make_shared<std::vector<internal::ANF_PATH_PTR>>();
  internal::GetDataPaths(env_getitem->input(1), paths, std::make_shared<internal::ANF_PATH>(1, env_getitem), &stack);
  // Ignore repeatly nodes.
  std::unordered_set<AnfNodePtr> handled_env_sets;
  for (auto &path : *paths) {
    if (path->empty()) {
      continue;
    }
    if (!IsPrimitiveCNode(path->back(), prim::kPrimEnvSetItem)) {
      continue;
    }
    const auto &env_set = path->back()->cast<CNodePtr>();
    if (handled_env_sets.find(env_set) != handled_env_sets.end()) {
      continue;
    }
    auto env_get_key = GetValueNode<SymbolicKeyInstancePtr>(env_getitem->input(2));
    auto env_set_key = GetValueNode<SymbolicKeyInstancePtr>(env_set->input(2));
    if (!(*env_get_key == *env_set_key)) {
      MS_LOG(EXCEPTION) << "Env get:" << env_getitem->DebugString() << " and env_set:" << env_set->DebugString()
                        << " key don't match.";
    }
    // Erase env_set
    const auto &fg = env_set->func_graph();
    const auto &manager = fg->manager();
    manager->Replace(env_set, env_set->input(3));
  }
  return env_getitem->input(1);
}

AnfNodePtr IncorporateEnvGetitem::operator()(const OptimizerPtr &, const AnfNodePtr &node) {
  is_match_ = false;
  auto IsGCNode = [](const AnfNodePtr &node) -> bool {
    auto cnode = node->cast<CNodePtr>();
    if (cnode == nullptr || cnode->size() < 1) {
      return false;
    }
    return IsValueNode<FuncGraph>(cnode->input(0));
  };
  AnfVisitor::Match(prim::kPrimEnvGetItem, {IsGCNode, IsValueNode<SymbolicKeyInstance>, IsNode})(node);

  if (!is_match_) {
    return nullptr;
  }

  // {prim::kPrimEnvGetItem, {...}, C, Y}
  auto cnode = node->cast<CNodePtr>();
  auto inp1 = cnode->input(1)->cast<CNodePtr>();
  auto key = GetValueNode<SymbolicKeyInstancePtr>(cnode->input(2));
  auto default_v = cnode->input(3);

  // {G, Xs}
  auto inputs = inp1->inputs();
  auto fg = GetValueNode<FuncGraphPtr>(inputs[0]);
  auto new_fg = env_get_item_transform_(fg, key, default_v);
  if (fg->recursive() && bypass_recursive_) {
    MS_LOG(DEBUG) << "Bypass env_get_item transform for recursive fg=" << fg->ToString();
    return nullptr;
  }
  if (new_fg == nullptr) {
    return nullptr;
  }
  std::vector<AnfNodePtr> args;
  args.push_back(NewValueNode(new_fg));
  (void)args.insert(args.end(), inputs.begin() + 1, inputs.end());

  return node->func_graph()->NewCNode(args);
}

AnfNodePtr IncorporateEnvGetitemSwitch::operator()(const OptimizerPtr &, const AnfNodePtr &node) {
  is_match_ = false;
  auto IsSwNode = [](const AnfNodePtr &node) -> bool {
    auto cnode = node->cast<CNodePtr>();
    if (cnode == nullptr || cnode->size() < 1) {
      return false;
    }
    std::vector<CNodePtr> path;
    return IsPrimitiveCNode(cnode, prim::kPrimSwitch);
  };
  AnfVisitor::Match(prim::kPrimEnvGetItem, {IsSwNode, IsValueNode<SymbolicKeyInstance>, IsNode})(node);
  if (!is_match_ || node->func_graph() == nullptr) {
    return nullptr;
  }

  // {prim::kPrimEnvGetItem, {...}, C, Y}
  auto cnode = node->cast<CNodePtr>();
  auto inp1 = cnode->input(1)->cast<CNodePtr>();
  auto key = GetValueNode<SymbolicKeyInstancePtr>(cnode->input(2));
  auto default_v = cnode->input(3);

  // {{prim::kPrimSwitch, X, G1, G2}, Xs}
  auto inputs = inp1->inputs();
  is_match_ = false;
  AnfVisitor::Match(prim::kPrimSwitch, {IsNode, IsValueNode<FuncGraph>, IsValueNode<FuncGraph>})(inputs[0]);
  if (!is_match_) {
    return nullptr;
  }
  // {prim::kPrimSwitch, X, G1, G2}
  auto sw = inputs[0]->cast<CNodePtr>();
  auto x = sw->input(1);
  auto g1 = GetValueNode<FuncGraphPtr>(sw->input(2));
  auto g2 = GetValueNode<FuncGraphPtr>(sw->input(3));
  auto new_g1 = env_get_item_transform_(g1, key, default_v);
  auto new_g2 = env_get_item_transform_(g2, key, default_v);
  if (new_g1 == nullptr || new_g2 == nullptr) {
    return nullptr;
  }
  auto fg = node->func_graph();
  auto new_sw = fg->NewCNode({NewValueNode(prim::kPrimSwitch), x, NewValueNode(new_g1), NewValueNode(new_g2)});

  std::vector<AnfNodePtr> args{new_sw};
  (void)args.insert(args.end(), inputs.begin() + 1, inputs.end());

  return fg->NewCNode(args);
}

AnfNodePtr IncorporateEnvGetitemSwitchLayer::operator()(const OptimizerPtr &, const AnfNodePtr &node) {
  is_match_ = false;
  AnfVisitor::Match(prim::kPrimEnvGetItem, {IsCNode, IsValueNode<SymbolicKeyInstance>, IsNode})(node);
  if (!is_match_ || node->func_graph() == nullptr) {
    return nullptr;
  }
  // {prim::kPrimEnvGetItem, {...}, C, Y}
  auto cnode = node->cast<CNodePtr>();
  auto inp1 = cnode->input(1)->cast<CNodePtr>();
  auto key = GetValueNode<SymbolicKeyInstancePtr>(cnode->input(2));
  auto default_v = cnode->input(3);

  // {{prim::kPrimSwitchLayer, X, {prim::kPrimMakeTuple, G1, G2...}}, Xs}, Ys}
  auto &inputs_outer = inp1->inputs();
  if (!inputs_outer[0]->isa<CNode>()) {
    return nullptr;
  }
  std::vector<AnfNodePtr> args_outer;
  args_outer.insert(args_outer.end(), inputs_outer.begin() + 1, inputs_outer.end());
  auto &input_switch_layer = inputs_outer[0]->cast<CNodePtr>()->inputs();

  is_match_ = false;
  AnfVisitor::Match(prim::kPrimSwitchLayer, {IsNode, IsCNode})(input_switch_layer[0]);
  if (!is_match_) {
    return nullptr;
  }
  std::vector<AnfNodePtr> args;
  (void)args.insert(args.end(), input_switch_layer.begin() + 1, input_switch_layer.end());

  // {prim::kPrimSwitchLayers, X, {prim::kPrimMakeTuple, G1, G2...}}
  auto sw = input_switch_layer[0]->cast<CNodePtr>();
  std::vector<FuncGraphPtr> graphs{};
  auto graphs_cnode = sw->input(2)->cast<CNodePtr>();
  auto &graphs_inputs = graphs_cnode->inputs();
  if (IsPrimitiveCNode(graphs_cnode, prim::kPrimMakeTuple) && graphs_inputs.size() >= 2 &&
      IsValueNode<FuncGraph>(graphs_inputs[1])) {
    (void)std::transform(graphs_inputs.begin() + 1, graphs_inputs.end(), std::back_inserter(graphs),
                         [](const AnfNodePtr &vnode) { return GetValueNode<FuncGraphPtr>(vnode); });
  }
  if (graphs.empty()) {
    return nullptr;
  }

  auto fg = node->func_graph();
  std::vector<AnfNodePtr> layers;
  for (auto &graph : graphs) {
    auto fg_transform = env_get_item_transform_(graph, key, default_v);
    if (fg_transform == nullptr) {
      return nullptr;
    }
    layers.push_back(NewValueNode(fg_transform));
  }
  auto layers_node = fg->NewCNode(prim::kPrimMakeTuple, layers);
  auto new_sw = fg->NewCNode({NewValueNode(prim::kPrimSwitchLayer), sw->input(1), layers_node});
  args.insert(args.begin(), new_sw);
  auto inner_call = fg->NewCNode(args);
  args_outer.insert(args_outer.begin(), inner_call);
  return fg->NewCNode(args_outer);
}
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore