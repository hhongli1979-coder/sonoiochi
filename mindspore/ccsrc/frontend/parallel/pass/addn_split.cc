/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "frontend/parallel/pass/addn_split.h"
#include <memory>
#include <vector>
#include <list>
#include <algorithm>
#include <string>
#include "mindspore/core/ops/sequence_ops.h"
#include "mindspore/core/ops/array_ops.h"
#include "mindspore/core/ops/other_ops.h"
#include "mindspore/core/ops/framework_ops.h"
#include "frontend/parallel/ops_info/ops_utils.h"
#include "frontend/parallel/device_manager.h"
#include "include/common/utils/parallel_context.h"
#include "frontend/parallel/step_parallel_utils.h"
#include "include/common/utils/utils.h"
#include "include/common/utils/comm_manager.h"

namespace mindspore {
namespace parallel {
namespace {
inline bool is_unsorted_segment_sum(const AnfNodePtr &node) {
  if (IsPrimitiveCNode(node, prim::kPrimUnsortedSegmentSum)) {
    return true;
  }
  return false;
}

inline bool is_make_tuple(const AnfNodePtr &node) {
  if (IsPrimitiveCNode(node, prim::kPrimMakeTuple)) {
    return true;
  }
  return false;
}

inline float computeInputSize(const AnfNodePtr &node) {
  CNodePtr cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  for (size_t index = 0; index < cnode->inputs().size(); ++index) {
    auto res = cnode->input(index);
  }
  return 1;
}

inline void addUnsortedSegmentSumToInputs(const AnfNodePtr &unsorted_segment_node, const AnfNodePtr &make_tuple_node) {
  CNodePtr cnode = make_tuple_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  for (size_t index = 0; index < cnode->inputs().size(); ++index) {
    auto inputs = cnode->input(index);
    // create the unsorted_node
    // std::vector<AnfNodePtr> depend_inputs{NewValueNode(prim::kPrimUnsortedSegmentSum),
    //                                     inputs};
    // auto depend_node = dest->func_graph()->NewCNode(depend_inputs);
    // depend_node->set_abstract(input_node->abstract()->Clone());
  }
}

}  // namespace

void AddNSplitAddIfTooLarge(const FuncGraphPtr &graph) {
//   if (parallel::g_device_manager == nullptr) {
//     MS_LOG(INFO) << "parallel::g_device_manager is not initialized.";
//     return;
//   }
  MS_EXCEPTION_IF_NULL(graph);
  if (!IsTraining(graph->manager())) {
    MS_LOG(INFO) << "Skip overlap in Evaluation.";
    return;
  }
  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
//   if (!parallel::IsAutoParallelCareGraph(graph)) {
//     return;
//   }
  std::list<CNodePtr> orders = graph->GetOrderedCnodes();
  std::vector<CNodePtr> origin_nodes_topological(orders.cbegin(), orders.cend());
  CNodePtr first_receive_cnode = nullptr;
  for (auto &node : origin_nodes_topological) {
    if (!is_unsorted_segment_sum(node)) {
      continue;
    }
    auto unsorted_segment_node = node;
    auto users = manager->node_users()[node];
    for (auto &node : users) {
      if (!is_make_tuple(node.first)) {
        continue;
      }
      MS_LOG(INFO) << "The node is found " << node.first->DebugString();
      // compute size
      auto total_input_size = computeInputSize(node.first);
      if (total_input_size < 0.1) {
        continue;
      }
      // add new unsorted segment sum to the front
      addUnsortedSegmentSumToInputs(node.first, unsorted_segment_node);
    }
  }
}
}  // namespace parallel
}  // namespace mindspore
