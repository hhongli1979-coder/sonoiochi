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
#include "backend/common/pass/overlap_1b1f.h"

#include <memory>
#include <queue>
#include <vector>
#include <utility>
#include <algorithm>

#include "mindspore/ops/op_def/nn_ops.h"
#include "mindspore/ops/op_def/other_ops.h"
#include "ir/graph_utils.h"
#include "include/common/utils/utils.h"
#include "include/common/utils/parallel_context.h"
#include "backend/common/graph_kernel/core/graph_kernel_utils.h"
#include "mindspore/core/include/utils/ms_context.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace opt {
namespace {}  // namespace

bool Overlap1b1f::DoOverlap1b1f(const KernelGraphPtr &kernel_graph) {
  kernel_graph->SetExecOrderByDefault();
  const auto &execution_order = kernel_graph->execution_order();
  auto manager = kernel_graph->manager();
  std::unordered_map<size_t, std::unordered_map<size_t, CNodePtr>> forward_input_points_map;
  std::unordered_map<size_t, std::unordered_map<size_t, CNodePtr>> backward_input_points_map;
  std::unordered_map<size_t, std::unordered_map<size_t, std::vector<CNodePtr>>> forward_output_points_map;
  std::unordered_map<size_t, std::unordered_map<size_t, std::vector<CNodePtr>>> backward_output_points_map;
  size_t min_index_1f1b = 0;
  for (const auto &cnode : execution_order) {
    if (!cnode->HasAttr(kCNodeAttr1f1bIndexFp) && !cnode->HasAttr(kCNodeAttr1f1bIndexBp)) {
      continue;
    }
    auto index_1f1b = cnode->HasAttr(kCNodeAttr1f1bIndexFp) ? GetValue<size_t>(cnode->GetAttr(kCNodeAttr1f1bIndexFp))
                                                            : GetValue<size_t>(cnode->GetAttr(kCNodeAttr1f1bIndexBp));
    if (min_index_1f1b == 0) {
      min_index_1f1b = index_1f1b;
    }
    if (cnode->HasAttr(kCNodeAttrForwardAll2AllInput)) {
      auto forward_a2a_input_index = GetValue<size_t>(cnode->GetAttr(kCNodeAttrForwardAll2AllInput));
      forward_input_points_map[index_1f1b][forward_a2a_input_index] = cnode;
    }
    if (cnode->HasAttr(kCNodeAttrForwardAll2AllOutput)) {
      auto forward_a2a_output_index = GetValue<size_t>(cnode->GetAttr(kCNodeAttrForwardAll2AllOutput));
      forward_output_points_map[index_1f1b][forward_a2a_output_index].push_back(cnode);
    }
    if (cnode->HasAttr(kCNodeAttrBackwardAll2AllInput)) {
      auto backward_a2a_input_index = GetValue<size_t>(cnode->GetAttr(kCNodeAttrBackwardAll2AllInput));
      backward_input_points_map[index_1f1b][backward_a2a_input_index] = cnode;
    }
    if (cnode->HasAttr(kCNodeAttrBackwardAll2AllOutput)) {
      auto backward_a2a_output_index = GetValue<size_t>(cnode->GetAttr(kCNodeAttrBackwardAll2AllOutput));
      backward_output_points_map[index_1f1b][backward_a2a_output_index].push_back(cnode);
    }
  }

  auto min_1b1f_size = std::min({forward_input_points_map.size(), forward_output_points_map.size(),
                                 backward_input_points_map.size(), backward_output_points_map.size()});
  for (size_t i = 0; i < min_1b1f_size; ++i) {
    auto index_1f1b = i + min_index_1f1b;
    if (forward_input_points_map.count(index_1f1b) == 0 || forward_output_points_map.count(index_1f1b) == 0 ||
        backward_input_points_map.count(index_1f1b) == 0 || backward_output_points_map.count(index_1f1b) == 0) {
      MS_LOG(ERROR) << "The 1b1f index " << index_1f1b << " is not found in pipeline scheduler.";
      return false;
    }
    auto forward_a2a_inputs = forward_input_points_map.at(index_1f1b);
    auto forward_a2a_outputs = forward_output_points_map.at(index_1f1b);
    auto backward_a2a_inputs = backward_input_points_map.at(index_1f1b);
    auto backward_a2a_outputs = backward_output_points_map.at(index_1f1b);
    auto min_a2a_size = std::min(
      {forward_a2a_inputs.size(), forward_a2a_outputs.size(), backward_a2a_inputs.size(), backward_a2a_outputs.size()});
    for (size_t j = 0; j < min_a2a_size; ++j) {
      if (forward_a2a_inputs.count(j) == 0 || forward_a2a_outputs.count(j) == 0 || backward_a2a_inputs.count(j) == 0 ||
          backward_a2a_outputs.count(j) == 0) {
        MS_LOG(ERROR) << "The all2all index " << j << " is not found.";
        return false;
      }
      // foward_input -> backward_output
      // backwardinput -> next_forward_output
      for (const auto &backward_a2a_output : backward_a2a_outputs.at(j)) {
        common::AnfAlgo::InsertDepend(forward_a2a_inputs.at(j), backward_a2a_output, manager, kernel_graph,
                                      "1b1f_depend1");
      }
      if (j < min_a2a_size - 1) {
        for (const auto &forward_a2a_output : forward_a2a_outputs.at(j + 1)) {
          common::AnfAlgo::InsertDepend(backward_a2a_inputs.at(j), forward_a2a_output, manager, kernel_graph,
                                        "1b1f_depend2");
        }
      }
    }
  }
  return true;
}

bool Overlap1b1f::Run(const FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(func_graph);
  auto kernel_graph = func_graph->cast<KernelGraphPtr>();
  if (kernel_graph == nullptr) {
    MS_LOG(DEBUG) << "Failed convert func_graph to kernel_graph, skip it.";
    return false;
  }
  MS_LOG(DEBUG) << "Status record: start overlap grad reduce optimization. graph id: " << kernel_graph->graph_id();
  auto ret = DoOverlap1b1f(kernel_graph);
  MS_LOG(DEBUG) << "Status record: end overlap grad reduce optimization. graph id: " << kernel_graph->graph_id();
  return ret;
}
}  // namespace opt
}  // namespace mindspore
