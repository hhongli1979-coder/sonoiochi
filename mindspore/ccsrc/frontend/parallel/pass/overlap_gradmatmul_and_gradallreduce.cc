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

#include "frontend/parallel/pass/overlap_gradmatmul_and_gradallreduce.h"
#include <memory>
#include <vector>
#include <list>
#include <algorithm>
#include <string>

#include "mindspore/core/ops/math_ops.h"
#include "mindspore/core/ops/framework_ops.h"
#include "frontend/parallel/ops_info/ops_utils.h"
#include "frontend/parallel/device_manager.h"
#include "include/common/utils/parallel_context.h"
#include "frontend/parallel/step_parallel_utils.h"
#include "include/common/utils/utils.h"
#include "include/common/utils/comm_manager.h"
#include "ops/sequence_ops.h"
#include "ops/nn_optimizer_ops.h"

namespace mindspore {
namespace parallel {
namespace {
using Pattern = std::vector<std::pair<PrimitivePtr, int64_t>>;
constexpr size_t kIndexNotFound = 0;

bool IsForwardNode(const CNodePtr &cnode) {
  MS_EXCEPTION_IF_NULL(cnode);
  return !(cnode->HasPrimalAttr(kPrimalAttrForwardUniqueId) || cnode->HasAttr(kAttrDuplicated));
}

bool IsCellReuseForwardGraph(const FuncGraphPtr &graph) { return graph->has_flag(FUNC_GRAPH_FLAG_CELL_REUSE); }

bool IsGradMatmulForWeight(const CNodePtr &matmul_cnode) {
  MS_EXCEPTION_IF_NULL(matmul_cnode);
  if (!IsPrimitiveCNode(matmul_cnode, prim::kPrimMatMul)) {
    return false;
  }
  auto func_graph = matmul_cnode->func_graph();
  MS_EXCEPTION_IF_NULL(func_graph);
  auto manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  auto node_users = manager->node_users()[matmul_cnode];
  return node_users.size() == 1 && IsPrimitiveCNode(node_users.front().first, prim::kPrimAssignAdd);
}

size_t GetCommNodeIndexFromGradMatmulInputs(const CNodePtr matmul_cnode) {
  MS_EXCEPTION_IF_NULL(matmul_cnode);
  if (!IsPrimitiveCNode(matmul_cnode, prim::kPrimMatMul)) {
    return kIndexNotFound;
  }
  auto input_nodes = matmul_cnode->inputs();
  for (size_t i = 1; i < input_nodes.size(); ++i) {
    auto input_cnode = input_nodes[i]->cast<CNodePtr>();
    if (input_cnode != nullptr && input_cnode->HasPrimalAttr(kPrimalAttrForwardCommNodeUniqueId)) {
      return i;
    }
  }
  return kIndexNotFound;
}

size_t GetNotCommNodeIndexFromGradMatmulInputs(const CNodePtr matmul_cnode) {
  MS_EXCEPTION_IF_NULL(matmul_cnode);
  if (!IsPrimitiveCNode(matmul_cnode, prim::kPrimMatMul)) {
    return kIndexNotFound;
  }
  auto input_nodes = matmul_cnode->inputs();
  for (size_t i = 1; i < input_nodes.size(); ++i) {
    auto input_cnode = input_nodes[i]->cast<CNodePtr>();
    if (input_cnode == nullptr || !input_cnode->HasPrimalAttr(kPrimalAttrForwardCommNodeUniqueId)) {
      return i;
    }
  }
  return kIndexNotFound;
}

FuncGraphPtr GetCellReuseBackwardGraph(const FuncGraphPtr &forward_graph) {
  AnfNodePtr node = forward_graph->get_return();
  Pattern patterns = {{prim::kPrimReturn, kIndex1}, {prim::kPrimMakeTuple, kIndex2}, {prim::kPrimPartial, kIndex1}};
  for (const auto &pattern : patterns) {
    auto cnode = node->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(cnode);
    if (!IsPrimitiveCNode(cnode, pattern.first)) {
      return nullptr;
    }
    auto prev_node_index = pattern.second;
    if (prev_node_index >= SizeToLong(cnode->inputs().size())) {
      return nullptr;
    }
    node = cnode->input(prev_node_index);
  }
  return GetValueNode<FuncGraphPtr>(node);
}

void ExtractForwardNodes(const std::vector<CNodePtr> &origin_nodes_topological,
                         std::vector<std::string> *forward_comm_node_unique_id_list,
                         std::vector<std::string> *forward_matmul_unique_id_list) {
  MS_EXCEPTION_IF_NULL(forward_comm_node_unique_id_list);
  MS_EXCEPTION_IF_NULL(forward_matmul_unique_id_list);
  for (auto &node : origin_nodes_topological) {
    if (!IsForwardNode((node))) {
      continue;
    }
    if (!node->HasPrimalAttr(kPrimalAttrForwardCommNodeUniqueId)) {
      continue;
    }
    auto prim = GetCNodePrimitive(node);
    auto instance_name = prim->instance_name();
    if (instance_name.find("forward_op") == std::string::npos) {
      continue;
    }
    auto matmul_node = RealInputNode(node, 1);
    if (!IsPrimitiveCNode(matmul_node, prim::kPrimMatMul)) {
      continue;
    }
    auto matmul_cnode = matmul_node->cast<CNodePtr>();
    if (!matmul_cnode->HasPrimalAttr(kPrimalAttrUniqueId)) {
      continue;
    }
    auto forward_comm_node_unique_id = GetValue<std::string>(node->GetPrimalAttr(kPrimalAttrForwardCommNodeUniqueId));
    (*forward_comm_node_unique_id_list).push_back(forward_comm_node_unique_id);
    auto matmul_unique_id = GetValue<std::string>(matmul_cnode->GetPrimalAttr(kPrimalAttrUniqueId));
    (*forward_matmul_unique_id_list).push_back(matmul_unique_id);
  }
}

void ExtractBackwardNodes(const std::vector<CNodePtr> &origin_nodes_topological,
                          const std::vector<std::string> &forward_comm_node_unique_id_list,
                          const std::vector<std::string> &forward_matmul_unique_id_list,
                          std::vector<CNodePtr> *backward_comm_node_list, std::vector<CNodePtr> *backward_matmul_list) {
  for (auto &node : origin_nodes_topological) {
    if (!node->HasPrimalAttr(kPrimalAttrForwardUniqueId)) {
      continue;
    }
    if (!IsPrimitiveCNode(node, prim::kPrimMatMul)) {
      continue;
    }
    auto matmul_cnode = node->cast<CNodePtr>();
    auto forward_unique_id = GetValue<std::string>(node->GetPrimalAttr(kPrimalAttrForwardUniqueId));
    if (std::find(forward_matmul_unique_id_list.begin(), forward_matmul_unique_id_list.end(), forward_unique_id) ==
        forward_matmul_unique_id_list.end()) {
      continue;
    }
    if (IsGradMatmulForWeight(matmul_cnode)) {
      (*backward_matmul_list).push_back(matmul_cnode);
      continue;
    }

    auto pre_comm_cnode_index = GetCommNodeIndexFromGradMatmulInputs(matmul_cnode);
    if (pre_comm_cnode_index == kIndexNotFound) {
      continue;
    }
    auto pre_comm_cnode = matmul_cnode->input(pre_comm_cnode_index)->cast<CNodePtr>();
    auto pre_cnode_forward_comm_unique_id =
      GetValue<std::string>(pre_comm_cnode->GetPrimalAttr(kPrimalAttrForwardCommNodeUniqueId));
    if (std::find(forward_comm_node_unique_id_list.begin(), forward_comm_node_unique_id_list.end(),
                  pre_cnode_forward_comm_unique_id) != forward_comm_node_unique_id_list.end()) {
      (*backward_comm_node_list).push_back(pre_comm_cnode);
    }
  }
  std::sort(
    backward_comm_node_list->begin(), backward_comm_node_list->end(),
    [&](const CNodePtr &cnode1, const CNodePtr &cnode2) {
      auto id1 = GetValue<std::string>(cnode1->GetPrimalAttr(kPrimalAttrForwardCommNodeUniqueId));
      auto id2 = GetValue<std::string>(cnode2->GetPrimalAttr(kPrimalAttrForwardCommNodeUniqueId));
      size_t index1 = std::find(forward_comm_node_unique_id_list.begin(), forward_comm_node_unique_id_list.end(), id1) -
                      forward_comm_node_unique_id_list.begin();
      size_t index2 = std::find(forward_comm_node_unique_id_list.begin(), forward_comm_node_unique_id_list.end(), id2) -
                      forward_comm_node_unique_id_list.begin();
      return index1 > index2;
    });
  std::sort(
    backward_matmul_list->begin(), backward_matmul_list->end(), [&](const CNodePtr &cnode1, const CNodePtr &cnode2) {
      auto id1 = GetValue<std::string>(cnode1->GetPrimalAttr(kPrimalAttrForwardUniqueId));
      auto id2 = GetValue<std::string>(cnode2->GetPrimalAttr(kPrimalAttrForwardUniqueId));
      size_t index1 = std::find(forward_matmul_unique_id_list.begin(), forward_matmul_unique_id_list.end(), id1) -
                      forward_matmul_unique_id_list.begin();
      size_t index2 = std::find(forward_matmul_unique_id_list.begin(), forward_matmul_unique_id_list.end(), id2) -
                      forward_matmul_unique_id_list.begin();
      return index1 > index2;
    });
}
}  // namespace

void OverlapGradMatmulAndGradAllreduce(const FuncGraphPtr &graph) {
  if (parallel::g_device_manager == nullptr) {
    MS_LOG(INFO) << "parallel::g_device_manager is not initialized.";
    return;
  }
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto is_enable = ms_context->get_param<bool>(MS_CTX_GRAD_COMM_OVERLAP);
  if (!is_enable) {
    return;
  }
  auto manager = graph->manager();

  FuncGraphPtr forward_graph = graph;
  FuncGraphPtr backward_graph = graph;
  for (const auto &each_graph : manager->func_graphs()) {
    if (IsCellReuseForwardGraph(each_graph)) {
      forward_graph = each_graph;
      backward_graph = GetCellReuseBackwardGraph(forward_graph);
      if (backward_graph == nullptr) {
        MS_LOG(WARNING)
          << "Failed to find backward cell reuse graph, skip pass 'overlap_gradmatmul_and_gradallreduce'.";
        return;
      }
      break;
    }
  }

  std::list<CNodePtr> forward_orders = forward_graph->GetOrderedCnodes();
  std::vector<CNodePtr> forward_origin_nodes_topological(forward_orders.cbegin(), forward_orders.cend());
  std::list<CNodePtr> backward_orders = backward_graph->GetOrderedCnodes();
  std::vector<CNodePtr> backward_origin_nodes_topological(backward_orders.cbegin(), backward_orders.cend());
  std::vector<std::string> forward_comm_node_unique_id_list;
  std::vector<std::string> forward_matmul_unique_id_list;
  std::vector<CNodePtr> backward_comm_node_list;
  std::vector<CNodePtr> backward_matmul_list;
  ExtractForwardNodes(forward_origin_nodes_topological, &forward_comm_node_unique_id_list,
                      &forward_matmul_unique_id_list);
  ExtractBackwardNodes(backward_origin_nodes_topological, forward_comm_node_unique_id_list,
                       forward_matmul_unique_id_list, &backward_comm_node_list, &backward_matmul_list);
  if (backward_comm_node_list.size() != backward_matmul_list.size() || backward_comm_node_list.empty()) {
    MS_LOG(INFO) << "backward_comm_node_list.size():" << backward_comm_node_list.size()
                 << ", backward_matmul_list.size():" << backward_matmul_list.size();
    return;
  }
  for (size_t i = 0; i < backward_matmul_list.size() - 1; ++i) {
    auto matmul_i = backward_matmul_list[i];
    auto comm_i1 = backward_comm_node_list[i + 1];
    if (matmul_i->HasPrimalAttr(MICRO) || comm_i1->HasPrimalAttr(MICRO)) {
      if (!(matmul_i->HasPrimalAttr(MICRO) && comm_i1->HasPrimalAttr(MICRO))) {
        continue;
      }
      auto comm_micro = GetValue<int64_t>(comm_i1->GetPrimalAttr(MICRO));
      auto matmul_micro = GetValue<int64_t>(matmul_i->GetPrimalAttr(MICRO));
      if (comm_micro != matmul_micro) {
        continue;
      }
    }
    auto comm_i1_input = comm_i1->input(1);
    auto matmul_i_input_index = GetNotCommNodeIndexFromGradMatmulInputs(matmul_i);
    auto matmul_i_input = matmul_i->input(matmul_i_input_index);
    std::vector<AnfNodePtr> depend1_inputs{NewValueNode(prim::kPrimDepend), matmul_i_input, comm_i1_input};
    auto depend_node1 = matmul_i_input->func_graph()->NewCNode(depend1_inputs);
    depend_node1->set_abstract(matmul_i_input->abstract()->Clone());
    depend_node1->AddAttr("matmul_grad_depend1", MakeValue(true));
    depend_node1->AddAttr(kAttrCommInputDepend, MakeValue(true));
    MS_EXCEPTION_IF_NULL(depend_node1);
    manager->SetEdge(matmul_i, matmul_i_input_index, depend_node1);

    auto comm_i1_output = manager->node_users()[comm_i1].front().first;
    std::vector<AnfNodePtr> depend2_inputs{NewValueNode(prim::kPrimDepend), comm_i1, matmul_i};
    auto depend_node2 = comm_i1->func_graph()->NewCNode(depend2_inputs);

    depend_node2->set_abstract(comm_i1->abstract()->Clone());
    depend_node2->AddAttr("matmul_grad_depend2", MakeValue(true));
    MS_EXCEPTION_IF_NULL(depend_node2);
    manager->SetEdge(comm_i1_output, manager->node_users()[comm_i1].front().second, depend_node2);
  }
}
}  // namespace parallel
}  // namespace mindspore
