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

#include "frontend/parallel/pass/label_fine_grained_interleaved_index.h"
#include <memory>
#include <list>
#include <vector>
#include <string>
#include <algorithm>
#include <queue>
#include <utility>
#include "mindspore/core/ops/framework_ops.h"
#include "mindspore/core/ops/array_ops.h"
#include "include/common/utils/utils.h"
#include "frontend/parallel/step_parallel.h"

namespace mindspore {
namespace parallel {
namespace {
using Pattern = std::vector<std::pair<PrimitivePtr, int64_t>>;
constexpr char kAttrFineGrainedInterleavedBlockIndex[] = "fine_grained_interleaved_index";
constexpr size_t kExpectInterleavedNum = 2;
const size_t interleaved_size = 2;

constexpr auto kGradientsFlag = "Gradients";
const size_t node_size_two = 2;
const size_t node_size_three = 3;
using interleaved_node_pair_vector = std::vector<std::pair<size_t, std::vector<CNodePtr>>>;

bool IsCellReuseForwardGraph(const FuncGraphPtr &graph) { return graph->has_flag(FUNC_GRAPH_FLAG_CELL_REUSE); }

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

bool IsForwardNode(const CNodePtr &cnode) {
  MS_EXCEPTION_IF_NULL(cnode);
  return !(cnode->HasPrimalAttr(kPrimalAttrForwardUniqueId) || cnode->HasAttr(kAttrDuplicated));
}

bool IsBpropNode(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  if (!node->isa<CNode>()) {
    return false;
  }
  return node->fullname_with_scope().find(kGradientsFlag) == 0;
}

void SpreadFineGrainedInterleavedIndexForForwardCommNodes(const CNodePtr &input_node, size_t fine_grained_block_index,
                                                          size_t fine_grained_interleaved_index) {
  std::queue<CNodePtr> node_queue;
  node_queue.push(input_node);
  size_t forward_order = 0;

  auto func_graph = input_node->func_graph();
  MS_EXCEPTION_IF_NULL(func_graph);
  auto manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  while (!node_queue.empty()) {
    auto cnode = node_queue.front();
    node_queue.pop();
    auto cnode_users = manager->node_users()[cnode];
    auto spread_size = cnode_users.size();
    for (const auto &cnode_user : cnode_users) {
      auto next_node = cnode_user.first;
      auto next_cnode = next_node->cast<CNodePtr>();
      if (next_cnode == nullptr) {
        continue;
      }
      // BFS end search contition
      if (IsPrimitiveCNode(next_cnode, prim::kPrimConcat) &&
          next_cnode->HasPrimalAttr(kAttrFineGrainedInterleavedBlockIndex)) {
        continue;
      }

      if (IsOneOfPrimitiveCNode(cnode, {prim::kPrimDepend, prim::kPrimLoad}) && cnode_user.second == kIndex2) {
        continue;
      }
      if (!IsForwardNode(next_cnode) || IsPrimitiveCNode(next_cnode, prim::kPrimUpdateState)) {
        continue;
      }
      if (next_cnode->HasAttr(FINE_GRAINED_INTERLEAVED_TAG)) {
        continue;
      }
      next_cnode->AddAttr(FINE_GRAINED_INTERLEAVED_TAG, MakeValue<size_t>(fine_grained_interleaved_index));
      node_queue.push(next_cnode);
      if (next_cnode->HasPrimalAttr(kPrimalAttrForwardCommNodeUniqueId)) {
        next_cnode->AddAttr(parallel::FINE_GRAINED_INTERLEAVED_BLOCK, MakeValue<size_t>(fine_grained_block_index));
        next_cnode->AddAttr(parallel::MICRO_INTERLEAVED_INDEX, MakeValue<size_t>(fine_grained_interleaved_index));
        next_cnode->AddAttr(parallel::MICRO_INTERLEAVED_FORWARD_COMM_ORDER, MakeValue<size_t>(forward_order));
        forward_order++;
      }
    }
  }
}

void LabelMicroInterleavedIndexForBackwardCommNodes(const std::vector<CNodePtr> &all_nodes) {
  mindspore::HashMap<std::string, CNodePtr> forward_comm_nodes_map;
  mindspore::HashMap<std::string, CNodePtr> grad_forward_comm_nodes_map;
  for (auto &cnode : all_nodes) {
    if (!IsPrimitiveCNode(cnode)) {
      continue;
    }
    if (!cnode->HasPrimalAttr(kPrimalAttrForwardCommNodeUniqueId)) {
      continue;
    }
    auto forward_node_unique_id = GetValue<std::string>(cnode->GetPrimalAttr(kPrimalAttrForwardCommNodeUniqueId));
    if (IsBpropNode(cnode)) {
      grad_forward_comm_nodes_map[forward_node_unique_id] = cnode;
      continue;
    }
    if (cnode->HasAttr(kAttrDuplicated)) {
      continue;
    }
    forward_comm_nodes_map[forward_node_unique_id] = cnode;
  }
  for (auto &pair : grad_forward_comm_nodes_map) {
    if (forward_comm_nodes_map.find(pair.first) == forward_comm_nodes_map.end()) {
      continue;
    }
    auto forward_node = forward_comm_nodes_map[pair.first];
    if (!forward_node->HasAttr(parallel::MICRO_INTERLEAVED_INDEX) ||
        !forward_node->HasAttr(parallel::MICRO_INTERLEAVED_FORWARD_COMM_ORDER)) {
      continue;
    }
    pair.second->AddAttr(parallel::MICRO_INTERLEAVED_INDEX, forward_node->GetAttr(parallel::MICRO_INTERLEAVED_INDEX));
    pair.second->AddAttr(parallel::MICRO_INTERLEAVED_FORWARD_COMM_ORDER,
                         forward_node->GetAttr(parallel::MICRO_INTERLEAVED_FORWARD_COMM_ORDER));
  }
}

void LabelFineGrainedInterleavedIndex(const FuncGraphPtr &graph) {
  if (parallel::ParallelContext::GetInstance()->parallel_mode() != parallel::kSemiAutoParallel &&
      parallel::ParallelContext::GetInstance()->parallel_mode() != parallel::kAutoParallel) {
    return;
  }

  MS_EXCEPTION_IF_NULL(graph);
  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);

  FuncGraphPtr forward_graph = graph;
  FuncGraphPtr backward_graph = graph;
  static const auto is_cell_reuse = common::GetEnv("MS_DEV_CELL_REUSE") != "0";
  if (is_cell_reuse) {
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
  }

  // 1. 找到正向所有打了标签的StridedSlice算子，通过map维护，每个输入有且仅有连到两个StridedSlice
  std::map<AnfNodePtr, AnfNodePtrList> forward_node_map;
  auto forward_order_cnodes = forward_graph->GetOrderedCnodes();
  CNodePtrList forward_order_cnode_list(forward_order_cnodes.cbegin(), forward_order_cnodes.cend());
  for (const auto &forward_cnode : forward_order_cnode_list) {
    if (IsPrimitiveCNode(forward_cnode, prim::kPrimStridedSlice) &&
        forward_cnode->HasPrimalAttr(kAttrFineGrainedInterleavedBlockIndex)) {
      auto input_node = forward_cnode->input(kIndex1);
      forward_node_map[input_node].push_back(forward_cnode);
    }
  }

  // 2. 按input，依次往后给通信打标签，直至遇到interleaved_end的Concat算子。
  for (const auto &forward_node_pair : forward_node_map) {
    auto input_node = forward_node_pair.first;
    auto interleaved_begin_node_list = forward_node_pair.second;
    if (interleaved_begin_node_list.size() != kExpectInterleavedNum) {
      MS_LOG(WARNING) << "For input_node '" << input_node->ToString()
                      << "', its interleaved num: " << interleaved_begin_node_list.size() << " is not equal to "
                      << kExpectInterleavedNum << ", skip it.";
      continue;
    }
    AnfNodePtrList interleaved_end_node_list;
    size_t interleaved_index = 0;
    for (const auto &interleaved_begin_node : interleaved_begin_node_list) {
      auto block_index =
        GetValue<int64_t>(GetCNodePrimitive(interleaved_begin_node)->GetAttr(kAttrFineGrainedInterleavedBlockIndex));
      SpreadFineGrainedInterleavedIndexForForwardCommNodes(interleaved_begin_node->cast<CNodePtr>(),
                                                           LongToSize(block_index), LongToSize(interleaved_index));
    }
  }
  // 3. 反向对应的通信打上标签
  auto backward_order_cnodes = backward_graph->GetOrderedCnodes();
  CNodePtrList backward_order_cnode_list(backward_order_cnodes.cbegin(), backward_order_cnodes.cend());
  LabelMicroInterleavedIndexForBackwardCommNodes(backward_order_cnode_list);
}
}  // namespace
}  // namespace parallel
}  // namespace mindspore
