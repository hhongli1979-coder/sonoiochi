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
CNodePtr CreateStridedSliceCNode(const parallel::Shape &begin, const parallel::Shape &end,
                                 const parallel::Shape &strides, const AnfNodePtr &node) {
  auto slice_op = parallel::CreateStridedSliceOp(0, begin, end, strides);
  auto slice_input = parallel::CreateInput(slice_op, node, parallel::STRIDEDSLICE);
  auto func_graph = node->func_graph();
  CNodePtr new_node = func_graph->NewCNode(slice_input);
  return new_node;
}

CNodePtr CreateAllGatherCNode(const AnfNodePtr &node, const std::string &group) {
  auto op = parallel::CreateAllGatherOp(group);
  auto allgather_input = parallel::CreateInput(op, node, "recompute_slice_allgather");
  auto func_graph = node->func_graph();
  CNodePtr new_node = func_graph->NewCNode(allgather_input);
  return new_node;
}

CNodePtr CreateAllGatherNode(const AnfNodePtr &activation_cnode, const parallel::Group &group) {
  if (group.GetDevNum() == 0) {
    MS_LOG(ERROR) << "The dev num of group should not be 0.";
    return nullptr;
  }
  CNodePtr allgather_cnode = CreateAllGatherCNode(activation_cnode, group.name());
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

CNodePtr CreateSliceNode(const CNodePtr &activation_cnode, std::vector<int64_t> slice_rank_ids) {
  auto output_shape = activation_cnode->abstract()->BuildShape();
  std::vector<int64_t> out_shape_element = output_shape->cast<abstract::ShapePtr>()->shape();
  if (out_shape_element.empty()) {
    return nullptr;
  }
  int64_t global_rank_id = parallel::g_device_manager->global_rank();
  int64_t stage_num = parallel::g_device_manager->stage_num();
  int64_t device_num = SizeToLong(parallel::g_device_manager->DeviceNum());
  int64_t stage_device_num = device_num / stage_num;
  int64_t local_rank_id = global_rank_id % stage_device_num;
  auto slice_size = int64_t(slice_rank_ids.size());
  size_t group_index = size_t(local_rank_id % slice_size);
  auto group_rank_id = slice_rank_ids[group_index];
  if (out_shape_element[0] % slice_size != 0) {
    MS_LOG(WARNING) << "The output_shape first dim:" << out_shape_element[0]
                    << " cannot be divisible by the repeated size: " << slice_size
                    << "The slice would not activate to this node: " << activation_cnode->DebugString();
    return nullptr;
  }
  std::vector<int64_t> slice_begin(out_shape_element.size(), 0);
  slice_begin[0] = (group_rank_id % slice_size) * (out_shape_element[0] / slice_size);
  std::vector<int64_t> slice_end = out_shape_element;
  slice_end[0] = (group_rank_id % slice_size + 1) * (out_shape_element[0] / slice_size);
  std::vector<int64_t> slice_strides(out_shape_element.size(), 1);
  CNodePtr slice_cnode = CreateStridedSliceCNode(slice_begin, slice_end, slice_strides, activation_cnode);
  slice_cnode->set_abstract(activation_cnode->abstract()->Clone());
  std::vector<int64_t> slice_shape = out_shape_element;
  slice_shape[0] = out_shape_element[0] / slice_size;
  std::shared_ptr<abstract::BaseShape> slice_base_shape = std::make_shared<abstract::Shape>(slice_shape);
  slice_cnode->abstract()->set_shape(slice_base_shape);
  slice_cnode->AddAttr("parallel_optimizer_slice", MakeValue(true));
  return slice_cnode;
}

bool is_step_in() {
  if (parallel::ParallelContext::GetInstance()->parallel_mode() != parallel::kSemiAutoParallel &&
      parallel::ParallelContext::GetInstance()->parallel_mode() != parallel::kAutoParallel) {
    return false;
  }
  static const auto enable_zero_plus = common::GetEnv("ENABLE_ZERO_PLUS");
  static const auto enable_zero_plus_bool = (enable_zero_plus == "1");
  static const auto graph_reuse_env = common::GetEnv("MS_DEV_CELL_REUSE");
  static const auto graph_reuse = (graph_reuse_env == "1" || graph_reuse_env == "2");
  if (graph_reuse || !enable_zero_plus_bool) {
    return false;
  }
  if (parallel::ParallelContext::GetInstance()->pipeline_stage_split_num() > 1 ||
      parallel::ParallelContext::GetInstance()->grad_accumulation_step() > 1) {
    return false;
  }
  return true;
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
  if (!prim->HasAttr(FUSION) || GetValue<int64_t>(prim->GetAttr(FUSION)) < 1) {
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

bool IsGradCommOps(const AnfNodePtr node) {
  if (!IsPrimitiveCNode(node, prim::kPrimAllReduce) && !IsPrimitiveCNode(node, prim::kPrimReduceScatter)) {
    return false;
  }
  auto prim = GetCNodePrimitive(node);
  auto instance_name = prim->instance_name();
  if (node->fullname_with_scope().find("Gradients") != 0) {
    return false;
  }
  if (!prim->HasAttr(FUSION) || GetValue<int64_t>(prim->GetAttr(FUSION)) < 1) {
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

CNodePtr FirstBpCNode(const std::vector<CNodePtr> origin_nodes_topological) {
  for (auto &node : origin_nodes_topological) {
    if (!IsPrimitiveCNode(node)) {
      continue;
    }
    if (node->fullname_with_scope().find("Gradients") == 0) {
      return node->cast<CNodePtr>();
    }
  }
  return nullptr;
}
}  // namespace

void SliceOptShardAllGatherActivation(const FuncGraphPtr &graph) {
  if (!is_step_in()) {
    return;
  }
  MS_EXCEPTION_IF_NULL(graph);
  auto manager = graph->manager();
  auto node_users_map = manager->node_users();
  MS_EXCEPTION_IF_NULL(manager);
  AnfNodePtr ret = graph->get_return();
  std::map<int64_t, std::vector<CNodePtr>> allgather_nodes;
  std::map<int64_t, std::vector<CNodePtr>> grad_comm_nodes;
  std::list<CNodePtr> orders = graph->GetOrderedCnodes();
  std::vector<CNodePtr> origin_nodes_topological(orders.cbegin(), orders.cend());
  auto max_fusion_id = 0;
  for (auto &node : origin_nodes_topological) {
    if (IsGradCommOps(node)) {
      auto grad_comm_cnode = node->cast<CNodePtr>();
      auto grad_comm_prim = GetCNodePrimitive(node);
      auto grad_comm_fusion_id = GetValue<int64_t>(grad_comm_prim->GetAttr(FUSION));
      grad_comm_nodes[grad_comm_fusion_id].push_back(grad_comm_cnode);
    }
    if (!IsParallelOptimizerAllGather(node)) {
      continue;
    }
    auto allgather_cnode = node->cast<CNodePtr>();
    auto prim = GetCNodePrimitive(node);
    auto fusion_id = GetValue<int64_t>(prim->GetAttr(FUSION));
    max_fusion_id = max_fusion_id > fusion_id ? max_fusion_id : fusion_id;
    auto group = GetValue<std::string>(prim->GetAttr(GROUP));
    auto rank_ids = parallel::g_device_manager->FindRankListByHashName(group);
    if (rank_ids.empty()) {
      continue;
    }
    // Create bp AllGather
    Group bp_allgather_group;
    auto dev_list = parallel::g_device_manager->CreateDeviceListByRankList(rank_ids);
    auto new_group_name = parallel::g_device_manager->GenerateGroupNameByRanks(rank_ids) + "_bp_parallel_opt";
    if (parallel::g_device_manager->CreateGroup(new_group_name, dev_list, &bp_allgather_group) != SUCCESS) {
      continue;
    }

    auto slice_node = CreateSliceNode(allgather_cnode, rank_ids);
    auto bp_allgather = CreateAllGatherNode(slice_node, bp_allgather_group);
    auto allgather_users = GetOutputNodesWithFilter(allgather_cnode, [&](const AnfNodePtr &anode) {
      return IsPrimitiveCNode(anode, prim::kPrimLoad) || IsPrimitiveCNode(anode, prim::kPrimCast)
             || IsPrimitiveCNode(anode, prim::kPrimDepend);
    });
    allgather_nodes[fusion_id].push_back(bp_allgather);
    std::vector<std::pair<AnfNodePtr, int>> allgather_bp_users;
    std::vector<std::pair<AnfNodePtr, int>> allgather_fp_users;
    FpBpUsers(allgather_users, &allgather_bp_users, &allgather_fp_users);
    // slice->bp_users
    for (const auto& node_pair : allgather_bp_users) {
      MS_LOG(INFO) << "====find bp users:" <<  node_pair.first->DebugString();
      manager->SetEdge(node_pair.first, node_pair.second, slice_node);
    }
    // allgather->slice->bp_users
    manager->Replace(slice_node, bp_allgather);
    // slice->depend->allgather-fp-users
    for (const auto& node_pair : allgather_fp_users) {
      auto fp_cnode = node_pair.first->cast<CNodePtr>();
      std::vector<AnfNodePtr> depend_inputs{NewValueNode(prim::kPrimDepend), fp_cnode->input(node_pair.second), slice_node};
      auto depend_node = graph->NewCNode(depend_inputs);
      depend_node->set_abstract(fp_cnode->input(node_pair.second)->abstract()->Clone());
      depend_node->AddAttr("opt_shard_slice_depend", MakeValue(true));
      manager->SetEdge(fp_cnode, node_pair.second, depend_node);
    }
  }
  // insert depend between each allgather
  auto iter = allgather_nodes.rbegin();
  for (int64_t i = 0; i < SizeToInt(allgather_nodes.size()) - 1; ++i) {
    auto current_allgather_list = iter->second;
    auto current_fusion_id = iter->first;
    std::vector<CNodePtr> grad_comm_node;
    if (grad_comm_nodes.count(current_fusion_id + 1) > 0) {
      grad_comm_node = grad_comm_nodes[current_fusion_id + 1];
    }
    if (i == 0) {
      for (const auto& current_allgather : current_allgather_list) {
        auto prim = GetCNodePrimitive(current_allgather);
        prim->AddAttr(FUSION, MakeValue<int64_t>(max_fusion_id + iter->first));
      }
    }
    auto next_allgather_list = (++iter)->second;
    std::vector<AnfNodePtr> make_tuple_inputs{NewValueNode(prim::kPrimMakeTuple)};
    std::copy(current_allgather_list.begin(), current_allgather_list.end(), std::back_inserter(make_tuple_inputs));
    auto next_nodes_tuple = graph->NewCNode(make_tuple_inputs);

    std::vector<AnfNodePtr> grad_comm_make_tuple_inputs{NewValueNode(prim::kPrimMakeTuple)};
    std::copy(grad_comm_node.begin(), grad_comm_node.end(), std::back_inserter(grad_comm_make_tuple_inputs));
    auto grad_comm_tuple = graph->NewCNode(grad_comm_make_tuple_inputs);
    for (const auto& next_allgather : next_allgather_list) {
      auto prim = GetCNodePrimitive(next_allgather);
      prim->AddAttr(FUSION, MakeValue<int64_t>(max_fusion_id + iter->first));
      std::vector<AnfNodePtr> depend_inputs{NewValueNode(prim::kPrimDepend), next_allgather->input(1),
                                            next_nodes_tuple};
      auto depend_node = graph->NewCNode(depend_inputs);
      depend_node->AddAttr("opt_shard_bp_ag_depend", MakeValue(true));
      manager->SetEdge(next_allgather, 1, depend_node);
      if (!grad_comm_node.empty()) {
        std::vector<AnfNodePtr> grad_comm_depend_inputs{NewValueNode(prim::kPrimDepend), next_allgather->input(1),
                                                        grad_comm_tuple};
        auto grad_comm_depend_node = graph->NewCNode(grad_comm_depend_inputs);
        grad_comm_depend_node->AddAttr("opt_shard_bp_ag_depend1", MakeValue(true));
        manager->SetEdge(next_allgather, 1, grad_comm_depend_node);
      }
    }
  }
  // insert depend for the first grad allgather
  // first_bp_node -> depend -> first_bp_allgathers
  auto first_bp_allgathers = *allgather_nodes.rbegin();
  auto first_bp_node = FirstBpCNode(origin_nodes_topological);
  if (!first_bp_node) {
    return;
  }
  for (const auto& first_bp_allgather : first_bp_allgathers.second) {
    std::vector<AnfNodePtr> depend_inputs{NewValueNode(prim::kPrimDepend), first_bp_allgather->input(1),
                                          first_bp_node};
    auto depend_node = graph->NewCNode(depend_inputs);
    depend_node->AddAttr("opt_shard_bp_ag_depend1", MakeValue(true));
    manager->SetEdge(first_bp_allgather, 1, depend_node);
  }
}
}  // namespace parallel
}  // namespace mindspore
