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

#include <vector>
#include "frontend/parallel/pipeline_transformer/detach_backward.h"
#include "ir/func_graph.h"
#include "ir/core_ops_primitive.h"
#include "ir/func_graph_cloner.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_a.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_m.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_g.h"
#include "frontend/parallel/step_parallel_utils.h"

namespace mindspore {
namespace parallel {
void DetachBackward::Init() {
  MS_EXCEPTION_IF_NULL(manager_);
  for (const auto &fg : manager_->func_graphs()) {
    // get closure graph
    if (fg->has_flag(FUNC_GRAPH_FLAG_CELL_REUSE)) {
      closure_graphs_.insert(fg);
    }
  }
  if (closure_graphs_.empty()) {
    MS_LOG(WARNING) << "Can't find cell reuse graph, detach backward pass is invalid.";
  }
}

std::vector<size_t> DetachBackward::DetachDxAndDwGraph(const FuncGraphPtr &fg, bool is_dw_fg,
                                                       const CNodePtr &partial_cnode,
                                                       std::vector<AnfNodePtr> *new_partial_inputs) {
  auto fg_output = fg->output()->cast<CNodePtr>();
  if (!IsPrimitiveCNode(fg_output, prim::kPrimMakeTuple)) {
    MS_LOG(EXCEPTION)
      << "Currenly, it's not supported to detach the output of backward func_graphs that are not tuples. func_graph:"
      << fg->ToString();
  }
  std::vector<AnfNodePtr> dx_out_inputs;
  std::vector<AnfNodePtr> dw_out_inputs;
  std::vector<size_t> dw_index;
  auto fg_params = fg->parameters();
  for (size_t i = 1; i < fg_output->inputs().size(); ++i) {
    auto cur_input = fg_output->input(i);
    if (!IsPrimitiveCNode(cur_input, prim::kPrimDepend)) {
      dx_out_inputs.emplace_back(cur_input);
      continue;
    }
    auto depend_c = cur_input->cast<CNodePtr>();
    if (!IsPrimitiveCNode(depend_c->input(2), prim::kPrimAssignAdd)) {
      dx_out_inputs.emplace_back(cur_input);
      continue;
    }
    auto assign_add_c = depend_c->input(2)->cast<CNodePtr>();
    // case1: MatMul(Dw)->assign_add->depend
    auto assign_add_input = assign_add_c->input(2);
    if (!IsPrimitiveCNode(assign_add_input, prim::kPrimMatMul) &&
        !IsPrimitiveCNode(assign_add_input, prim::kPrimTupleGetItem)) {
      dx_out_inputs.emplace_back(cur_input);
      continue;
    }
    auto dw_c = assign_add_input->cast<CNodePtr>();
    // case2: GMM(Dw)->TupleGetItem->assign_add->depend
    if (IsPrimitiveCNode(assign_add_input, prim::kPrimTupleGetItem)) {
      auto get_item_c_input = dw_c->input(1);
      if (!IsPrimitiveCNode(assign_add_input, prim::kPrimGroupedMatmul)) {
        dx_out_inputs.emplace_back(cur_input);
        continue;
      }
      dw_c = get_item_c_input->cast<CNodePtr>();
    }
    dw_index.emplace_back(i - 1);
    dw_out_inputs.emplace_back(cur_input);
    dx_out_inputs.emplace_back(dw_c->input(1));
    if (is_dw_fg) {
      auto fg_new_param = std::make_shared<Parameter>(fg);
      fg_params.emplace_back(fg_new_param);
      manager_->SetEdge(dw_c, 1, fg_new_param);
    }
  }
  auto no_used_index = HandleBwdGraphOutputs(dx_out_inputs, dw_out_inputs, is_dw_fg, fg, fg_params);
  for (size_t i = 2; i < partial_cnode->inputs().size(); ++i) {
    if (std::find(no_used_index.begin(), no_used_index.end(), i) == no_used_index.end()) {
      new_partial_inputs->emplace_back(partial_cnode->input(i));
    }
  }
  return dw_index;
}

AnfNodePtr DetachBackward::CreateMakeTuple(const FuncGraphPtr &fg, const std::vector<AnfNodePtr> &inputs) {
  MS_EXCEPTION_IF_NULL(fg);
  std::vector<AnfNodePtr> make_tuple_inputs = {NewValueNode(prim::kPrimMakeTuple)};
  make_tuple_inputs.insert(make_tuple_inputs.end(), inputs.begin(), inputs.end());
  auto make_tuple = fg->NewCNode(make_tuple_inputs);
  return make_tuple;
}

AnfNodePtr DetachBackward::CreateTupleGetItem(const FuncGraphPtr &fg, const AnfNodePtr &node, int64_t index) {
  MS_EXCEPTION_IF_NULL(fg);
  MS_EXCEPTION_IF_NULL(node);
  std::vector<AnfNodePtr> tuple_getitem_inputs = {NewValueNode(prim::kPrimTupleGetItem), node,
                                                  NewValueNode(MakeValue<int64_t>(index))};
  auto tuple_getitem = fg->NewCNode(tuple_getitem_inputs);
  return tuple_getitem;
}

std::vector<size_t> DetachBackward::HandleBwdGraphOutputs(const std::vector<AnfNodePtr> &dx_out_inputs,
                                                          const std::vector<AnfNodePtr> &dw_out_inputs, bool is_dw_fg,
                                                          const FuncGraphPtr &fg,
                                                          const std::vector<AnfNodePtr> &parameters) {
  auto output = fg->output();
  if (!is_dw_fg && dx_out_inputs.size() > 1) {
    auto make_tuple = CreateMakeTuple(fg, dx_out_inputs);
    manager_->Replace(output, make_tuple);
  }
  if (is_dw_fg && dw_out_inputs.size() > 1) {
    auto make_tuple = CreateMakeTuple(fg, dw_out_inputs);
    manager_->Replace(output, make_tuple);
    manager_->SetParameters(fg, parameters);
  }
  // Remove parameters not used after detach
  auto params = fg->parameters();
  std::vector<AnfNodePtr> parameter_used;
  std::vector<size_t> no_used_index;
  auto node_users_map = manager_->node_users();
  for (size_t i = 0; i < params.size(); ++i) {
    auto cur_param = params.at(i);
    if (node_users_map.at(cur_param).size() == 0) {
      no_used_index.emplace_back(i + 2);
      continue;
    }
    parameter_used.emplace_back(cur_param);
  }
  manager_->SetParameters(fg, parameter_used);
  return no_used_index;
}

CNodePtr DetachBackward::CreateDwCallNode(const NodeUsersMap &node_users_map, const CNodePtr &dx_call_node,
                                          const CNodePtr &closure_call_node, std::vector<size_t> dw_index) {
  auto cur_fg = closure_call_node->func_graph();
  auto dw_func = CreateTupleGetItem(cur_fg, closure_call_node, 2);
  std::vector<AnfNodePtr> dw_call_inputs = {dw_func};
  auto dx_call_users = node_users_map.at(dx_call_node);
  for (size_t i = 0; i < dw_index.size(); ++i) {
    for (const auto &dx_call_user : dx_call_users) {
      auto dx_user_node = dx_call_user.first->cast<CNodePtr>();
      if (!IsPrimitiveCNode(dx_user_node, prim::kPrimTupleGetItem)) {
        continue;
      }
      auto index = GetTupleGetItemIndex(dx_user_node);
      if (LongToSize(index) != dw_index[i]) {
        continue;
      }
      dw_call_inputs.emplace_back(dx_user_node);
    }
  }
  auto dw_call_node = cur_fg->NewCNode(dw_call_inputs);
  return dw_call_node;
}

void DetachBackward::HandleDataDependency(const std::vector<size_t> &dw_index, const FuncGraphPtr &fg) {
  auto node_users_map = manager_->node_users();
  auto fg_users = fg->func_graph_cnodes_index();
  for (const auto &fg_user : fg_users) {
    CNodePtr dx_call_node;
    auto closure_call_node = fg_user.first->first->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(closure_call_node);
    auto closure_call_users = node_users_map.at(closure_call_node);
    for (const auto &closure_call_user : closure_call_users) {
      if (!IsPrimitiveCNode(closure_call_user.first, prim::kPrimTupleGetItem)) {
        continue;
      }
      auto index = GetTupleGetItemIndex(closure_call_user.first->cast<CNodePtr>());
      if (index != 1) {
        continue;
      }

      // dx_func
      auto dx_func_users = node_users_map.at(closure_call_user.first);
      for (const auto &dx_func_user : dx_func_users) {
        if (dx_func_user.second != 0) {
          continue;
        }
        dx_call_node = dx_func_user.first->cast<CNodePtr>();
        break;
      }
    }
    MS_EXCEPTION_IF_NULL(dx_call_node);
    auto dw_call_node = CreateDwCallNode(node_users_map, dx_call_node, closure_call_node, dw_index);
    auto dw_call_fg = dw_call_node->func_graph();
    for (size_t i = 1; i < dw_call_node->inputs().size(); ++i) {
      auto cur_input = dw_call_node->input(i);
      auto get_item = CreateTupleGetItem(dw_call_fg, dw_call_node, i - 1);
      auto cur_input_users = node_users_map.at(cur_input);
      for (const auto &cur_input_user : cur_input_users) {
        manager_->SetEdge(cur_input_user.first, cur_input_user.second, get_item);
      }
    }
  }
}

void DetachBackward::HandleClosureGraph(const FuncGraphPtr &fg) {
  auto closure_output = fg->output()->cast<CNodePtr>();
  if (!IsPrimitiveCNode(closure_output, prim::kPrimMakeTuple)) {
    MS_LOG(EXCEPTION)
      << "Currenly, it's not supported to detach the output of backward func_graphs that are not tuples. func_graph:"
      << fg->ToString();
  }
  if (closure_output->inputs().size() < 3) {
    MS_LOG(EXCEPTION) << "Currenly, closure graph's outputs size less than 3 is not supported. closure_graph:"
                      << fg->ToString();
  }
  if (!IsPrimitiveCNode(closure_output->input(2), prim::kPrimPartial)) {
    MS_LOG(EXCEPTION) << "The Partial node was not found in the output of the closure graph. closure_graph:"
                      << fg->ToString();
  }
  auto partial_node = closure_output->input(2)->cast<CNodePtr>();
  auto bwd_fg = GetValueNode<FuncGraphPtr>(partial_node->input(1));
  MS_EXCEPTION_IF_NULL(bwd_fg);
  // detach dw fg
  auto dw_fg = BasicClone(bwd_fg);
  manager_->AddFuncGraph(dw_fg);
  std::vector<AnfNodePtr> partial_dw_inputs = {NewValueNode(prim::kPrimPartial), NewValueNode(dw_fg)};
  auto dw_index = DetachDxAndDwGraph(dw_fg, true, partial_node, &partial_dw_inputs);
  auto partial_dw_node = fg->NewCNode(partial_dw_inputs);

  // detach dx fg
  std::vector<AnfNodePtr> partial_dx_inputs = {NewValueNode(prim::kPrimPartial), NewValueNode(bwd_fg)};
  (void)DetachDxAndDwGraph(bwd_fg, false, partial_node, &partial_dx_inputs);
  auto partial_dx_node = fg->NewCNode(partial_dx_inputs);

  // Replace closure fg output
  std::vector<AnfNodePtr> closure_out_inputs = {closure_output->input(1), partial_dx_node, partial_dw_node};
  auto new_output = CreateMakeTuple(fg, closure_out_inputs);
  MS_EXCEPTION_IF_NULL(new_output);
  manager_->Replace(closure_output, new_output);

  // Handle dx dw data dependency
  HandleDataDependency(dw_index, fg);
}

void DetachBackward::Run() {
  for (const auto &fg : closure_graphs_) {
    HandleClosureGraph(fg);
  }
}
}  // namespace parallel
}  // namespace mindspore