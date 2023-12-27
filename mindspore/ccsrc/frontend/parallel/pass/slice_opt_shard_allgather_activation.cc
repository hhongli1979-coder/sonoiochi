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

#include "frontend/parallel/pass/slice_opt_shard_allgather_activation.h"
#include <memory>
#include <list>
#include <vector>
#include <string>
#include "mindspore/core/ops/core_ops.h"
#include "include/common/utils/utils.h"
#include "frontend/parallel/tensor_layout/construct_operator.h"
#include "frontend/parallel/step_parallel_utils.h"
#include "frontend/parallel/step_parallel.h"

namespace mindspore {
namespace parallel {
namespace {
CNodePtr CreateAllGatherCNode(const AnfNodePtr &node, const std::string &group, const FuncGraphPtr &func_graph) {
  auto op = parallel::CreateAllGatherOp(group);
  auto allgather_input = parallel::CreateInput(op, node, "recompute_slice_allgather");
  CNodePtr new_node = func_graph->NewCNode(allgather_input);
  return new_node;
}

CNodePtr CreateAllGatherNode(const AnfNodePtr &activation_cnode, const parallel::Group &group, const FuncGraphPtr &func_graph) {
  if (group.GetDevNum() == 0) {
    MS_LOG(ERROR) << "The dev num of group should not be 0.";
    return nullptr;
  }
  CNodePtr allgather_cnode = CreateAllGatherCNode(activation_cnode, group.name(), func_graph);
  allgather_cnode->set_abstract(activation_cnode->abstract()->Clone());
  auto ag_input_shape = allgather_cnode->abstract()->BuildShape();
  auto input_shape_element = ag_input_shape->cast<abstract::ShapePtr>()->shape();
  if (!input_shape_element.empty()) {
    input_shape_element[0] = input_shape_element[0] * group.GetDevNum();
  }
  auto ag_output_shape = std::make_shared<abstract::Shape>(input_shape_element);
  allgather_cnode->abstract()->set_shape(ag_output_shape);
  allgather_cnode->AddAttr(kAttrParallelOptBpAllGather, MakeValue(true));
  return allgather_cnode;
}

CNodePtr CreateReshapeNode(const AnfNodePtr &input_node, const Shape &dst_shape) {
  auto dst_shape_tensor = std::make_shared<mindspore::tensor::Tensor>(dst_shape, kInt32);
  auto dst_shape_value_node = NewValueNode(dst_shape_tensor);
  MS_EXCEPTION_IF_NULL(dst_shape_value_node);
  auto dst_shape_anf_node = dst_shape_value_node->cast<AnfNodePtr>();
  auto func_graph = input_node->func_graph();
  std::vector<AnfNodePtr> reshape_inputs{NewValueNode(prim::kPrimReshape), input_node, dst_shape_anf_node};
  CNodePtr new_node = func_graph->NewCNode(reshape_inputs);
  new_node->set_abstract(input_node->abstract()->Clone());
  new_node->abstract()->set_shape(std::make_shared<abstract::Shape>(dst_shape));
  return new_node;
}

CNodePtr CreateTransposeNode(const AnfNodePtr &input_node, const Shape &input_perm) {
  auto input_perm_tensor = std::make_shared<mindspore::tensor::Tensor>(input_perm, kInt32);
  auto input_perm_value_node = NewValueNode(input_perm_tensor);
  MS_EXCEPTION_IF_NULL(input_perm_value_node);
  auto input_perm_anf_node = input_perm_value_node->cast<AnfNodePtr>();
  auto func_graph = input_node->func_graph();
  std::vector<AnfNodePtr> transpose_inputs{NewValueNode(prim::kPrimTranspose), input_node, input_perm_anf_node};
  CNodePtr new_node = func_graph->NewCNode(transpose_inputs);
  new_node->set_abstract(input_node->abstract()->Clone());
  auto transpose_input_shape = new_node->abstract()->BuildShape();
  auto input_shape_element = transpose_input_shape->cast<abstract::ShapePtr>()->shape();
  if (input_shape_element.size() != input_perm.size()) {
    MS_LOG(EXCEPTION) << "The size of transpose input shape:" << input_shape_element
                      << " is not equal to input_perm:" << input_perm << " size.";
  }
  Shape new_shape = input_shape_element;
  for (size_t i = 0; i < input_perm.size(); ++i) {
    new_shape[i] = input_shape_element[size_t(input_perm[i])];
  }
  auto transpose_output_shape = std::make_shared<abstract::Shape>(new_shape);
  new_node->abstract()->set_shape(transpose_output_shape);
  return new_node;
}

bool IsParallelOptimizerAllGather(const AnfNodePtr node) {
  if (!IsPrimitiveCNode(node, prim::kPrimAllGather)) {
    return false;
  }
  auto prim = GetCNodePrimitive(node);
  auto instance_name = prim->instance_name();
  if (instance_name.find(parallel::PARALLEL_OPTIMIZER) == std::string::npos) {
    return false;
  }
  if (!prim->HasAttr(GROUP)) {
    return false;
  }
  if (prim->HasAttr(RECOMPUTE) && GetValue<bool>(prim->GetAttr(RECOMPUTE))) {
    return false;
  }
  return true;
}



void FpBpUsers(const std::vector<std::pair<AnfNodePtr, int>>& node_users, std::vector<std::pair<AnfNodePtr, int>>* bp_users,
               std::vector<std::pair<AnfNodePtr, int>>* fp_users) {
  std::vector<std::pair<AnfNodePtr, int>> result;
  for (const auto& node_pair : node_users) {
    auto node = node_pair.first;
    if (!node->isa<CNode>()) {
      continue;
    }
    if (node->fullname_with_scope().find("Gradients") == 0) {
      bp_users->push_back(node_pair);
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    if (cnode->HasAttr(kAttrDuplicated) && GetValue<bool>(cnode->GetAttr(kAttrDuplicated))) {
      bp_users->push_back(node_pair);
      continue;
    }
    fp_users->push_back(node_pair);
  }
}

std::vector<std::pair<AnfNodePtr, int>> GetNodeUsers(const AnfNodePtr &node, const FuncGraphManagerPtr &manager) {
  std::vector<std::pair<AnfNodePtr, int>> result_users;
  auto node_users = manager->node_users()[node];
  for (const auto& node_pair : node_users) {
    auto use_cnode = node_pair.first->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(use_cnode);
    if (!IsValueNode<FuncGraph>(use_cnode->input(0))) {
      result_users.push_back(node_pair);
      MS_LOG(INFO) << "=========normal user node:" << node_pair.first->DebugString();
      continue;
    }
    auto fg = GetValueNode<FuncGraphPtr>(use_cnode->input(0));
    auto fg_parameters = fg->parameters();
    auto param = fg_parameters[IntToSize(node_pair.second - 1)];
    auto param_node_users = manager->node_users()[param];
    //
    for (auto p : param_node_users) {
      MS_LOG(INFO) << "=========func user node:" << p.first->DebugString();
    }
    //
    std::copy(param_node_users.begin(), param_node_users.end(), std::back_inserter(result_users));
  }
  return result_users;
}

void ParallelOptAllGatherSplitInCellReuse(const FuncGraphPtr &graph) {
  auto manager = graph->manager();
  auto node_users_map = manager->node_users();
  MS_EXCEPTION_IF_NULL(manager);
  AnfNodePtr ret = graph->get_return();
  std::map<int64_t, std::vector<CNodePtr>> allgather_nodes;
  std::map<int64_t, std::vector<CNodePtr>> grad_comm_nodes;
  auto all_nodes = DeepScopedGraphSearch(ret);
  for (const auto &node : all_nodes) {
    if (!IsParallelOptimizerAllGather(node)) {
      continue;
    }
    auto allgather_cnode = node->cast<CNodePtr>();
    auto allgather_input = RealInputNode(allgather_cnode, 0);
    if (!allgather_input->isa<Parameter>()) {
      MS_LOG(WARNING) << "The input of allgather node:" << allgather_cnode->DebugString()
                      << " is not a parameter, it is:" << allgather_input->DebugString();
    }
    auto ag_param = allgather_input->cast<ParameterPtr>();
    if (!ag_param->param_info() || ag_param->param_info()->parallel_optimizer_plus_size() <= 1) {
      continue;
    }
    auto parallel_optimizer_plus_size = size_t(ag_param->param_info()->parallel_optimizer_plus_size());
    auto ag_prim = GetCNodePrimitive(allgather_cnode);
    auto ag_group = GetValue<std::string>(ag_prim->GetAttr(GROUP));
    auto ag_group_ranks = g_device_manager->FindRankListByHashName(ag_group);
    if (ag_group_ranks.size() % parallel_optimizer_plus_size != 0) {
      MS_LOG(EXCEPTION) << "The parallel_optimizer_plus_size of parameter:" << ag_param->fullname_with_scope()
                        << " should not larger than its optimizer shard size";
    }
    auto rank_id = g_device_manager->global_rank();
    auto current_rank_in_group_iter = std::find(ag_group_ranks.begin(), ag_group_ranks.end(), rank_id);
    size_t begin_idx = static_cast<size_t>(current_rank_in_group_iter - ag_group_ranks.begin()) % parallel_optimizer_plus_size;
    std::vector<int64_t> new_group_ranks1;
    for (size_t i = begin_idx; i < ag_group_ranks.size(); i+=parallel_optimizer_plus_size) {
      new_group_ranks1.push_back(ag_group_ranks[i]);
    }
    Group new_group1;
    if(g_device_manager->CreateGroup(new_group_ranks1, &new_group1) != SUCCESS) {
      MS_LOG(EXCEPTION) << "Create group for " << new_group_ranks1 << " failed.";
    }
    std::vector<int64_t> new_group_ranks2;
    for (size_t i = 0; i < parallel_optimizer_plus_size; ++i) {
      new_group_ranks2.push_back(*current_rank_in_group_iter);
      ++current_rank_in_group_iter;
    }
    Group new_group2;
    if(g_device_manager->CreateGroup(new_group_ranks2, &new_group2) != SUCCESS) {
      MS_LOG(EXCEPTION) << "Create group for " << new_group_ranks2 << " failed.";
    }
    auto new_allgather_op = CreateAllGatherNode(allgather_cnode->input(0), new_group2, allgather_cnode->func_graph());
    auto ag_shape = allgather_cnode->abstract()->BuildShape();
    auto ag_shape_element = ag_shape->cast<abstract::ShapePtr>()->shape();
    ag_shape_element[0] = ag_shape_element[0] / ag_group_ranks.size();
    ag_shape_element.insert(ag_shape_element.begin(), new_group_ranks1.size());
    auto reshape_node = CreateReshapeNode(new_allgather_op, ag_shape_element);
    Shape input_perm;
    for (size_t i = 0; i < ag_shape_element.size(); ++i) {
      input_perm.push_back(i);
    }
    if (input_perm.size() > 1) {
      input_perm[0] = 1;
      input_perm[1] = 0;
    }
    auto transpose_node = CreateTransposeNode(reshape_node, input_perm);
    auto allgather_users = GetNodeUsers(allgather_cnode, manager);
    manager->Replace(allgather_cnode, transpose_node);
    for (const auto& ag_user : allgather_users) {
      if (!ag_user.first->isa<CNode>()) {
        MS_LOG(EXCEPTION) << "The allgather user:" << ag_user.first->DebugString() << " is not a CNode.";
      }
      auto ag = ag_user.first->cast<CNodePtr>()->input(ag_user.second);
      auto new_allgather_op2 = CreateAllGatherNode(ag, new_group2, ag_user.first->func_graph());
      auto dst_shape2 = ag_shape->cast<abstract::ShapePtr>()->shape();
      auto reshape_op2 = CreateReshapeNode(new_allgather_op2, dst_shape2);
      manager->SetEdge(ag_user.first, ag_user.second, reshape_op2);
    }
  }
}
}  // namespace

void SliceOptShardAllGatherActivation(const FuncGraphPtr &graph) {
  static const auto graph_reuse_env = common::GetEnv("MS_DEV_CELL_REUSE");
  static const auto graph_reuse = (graph_reuse_env == "1" || graph_reuse_env == "2");
  MS_EXCEPTION_IF_NULL(graph);

  if (graph_reuse) {
    ParallelOptAllGatherSplitInCellReuse(graph);
  }

}
}  // namespace parallel
}  // namespace mindspore
