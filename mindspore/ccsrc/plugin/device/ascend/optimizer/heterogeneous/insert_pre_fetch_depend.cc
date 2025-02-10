/**
* Copyright 2024 Huawei Technologies Co., Ltd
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

#include "insert_pre_fetch_depend.h"

#include "include/common/utils/anfalgo.h"
#include "plugin/device/ascend/optimizer/heterogeneous/move_to_utils.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive.h"

namespace mindspore {
namespace opt {
void InsertPreFetchDepend::Init(const FuncGraphPtr &graph) {
  MS_EXCEPTION_IF_NULL(graph);
  func_graph_ = graph;
  kernel_graph_ = graph->cast<KernelGraphPtr>();
  MS_EXCEPTION_IF_NULL(kernel_graph_);
  manager_ = graph->manager();
  MS_EXCEPTION_IF_NULL(manager_);

  kernel_graph_->SetExecOrderByDefault();
  MakeExecOrderCache();
}

void InsertPreFetchDepend::MakeExecOrderCache() {
  const auto &execution_order = kernel_graph_->execution_order();
  for (size_t i = 0; i < execution_order.size(); ++i) {
    exec_order_cache_[execution_order[i]] = i;
  }
}

bool InsertPreFetchDepend::CalExecutionOrder(const CNodePtr &move_to_node, uint64_t prefetch, size_t *pre_exec_order,
                                             size_t *post_exec_order) {
  const auto users = manager_->node_users()[move_to_node];
  if (users.empty()) {
    return false;
  }
  size_t bw_node_exec_order = SIZE_MAX;
  for (const auto &user : users) {
    auto user_node = user.first->cast<CNodePtr>();
    const auto exec_order = exec_order_cache_[user_node];
    if (exec_order < bw_node_exec_order) {
      bw_node_exec_order = exec_order;
    }
  }
  if (prefetch + 1 > SizeToInt(bw_node_exec_order)) {
    return false;
  }
  if (prefetch + 1 == SizeToInt(bw_node_exec_order) && exec_order_cache_[move_to_node] == 0) {
    return false;
  }
  auto pre_order = bw_node_exec_order - 1 - prefetch;
  auto post_order = bw_node_exec_order - prefetch;
  const auto &execution_order = kernel_graph_->execution_order();
  const auto &move_to_input = common::AnfAlgo::VisitKernelWithReturnType(move_to_node->inputs()[kIndex1], kIndex0);
  if (move_to_input.first->isa<CNode>()) {
    const auto &input_conde = move_to_input.first->cast<CNodePtr>();
    const auto input_exec_order = exec_order_cache_[input_conde];
    if (pre_order <= input_exec_order) {
      pre_order = (bw_node_exec_order + input_exec_order) / kSizeTwo;
      post_order = pre_order + 1;
    }
  }
  if (execution_order[pre_order] == move_to_node) {
    pre_order -= 1;
  } else if (execution_order[post_order] == move_to_node) {
    post_order += 1;
  }
  *pre_exec_order = pre_order;
  *post_exec_order = post_order;
  return true;
}

void InsertPreFetchDepend::InsertDepend(const CNodePtr &move_to_node, uint64_t prefetch) {
  MS_EXCEPTION_IF_NULL(move_to_node);
  size_t pre_exec_order;
  size_t post_exec_order;
  if (!CalExecutionOrder(move_to_node, prefetch, &pre_exec_order, &post_exec_order)) {
    return;
  }
  const auto &execution_order = kernel_graph_->execution_order();
  const auto &pre_node = execution_order[pre_exec_order];
  MS_EXCEPTION_IF_NULL(pre_node);
  const auto &post_node = execution_order[post_exec_order];
  MS_EXCEPTION_IF_NULL(post_node);
  if (MoveToUtils::InsertDependNode(kernel_graph_, pre_node, move_to_node) == nullptr) {
    MS_LOG(WARNING) << "Insert depend for pre fetch " << move_to_node->fullname_with_scope() << " failed. Prefetch: "
                    << prefetch << ", pre node: " << pre_node->DebugString();
  }
  if (MoveToUtils::InsertDependNode(kernel_graph_, move_to_node, post_node) == nullptr) {
    MS_LOG(WARNING) << "Insert depend for pre fetch " << move_to_node->fullname_with_scope() << " failed. Prefetch: "
                    << prefetch << ", post node: " << post_node->DebugString();
  }
}

bool InsertPreFetchDepend::Run(const FuncGraphPtr &graph) {
  Init(graph);
  bool changed = false;
  const auto &execution_order = kernel_graph_->execution_order();
  for (const auto &cnode : execution_order) {
    if (!IsPrimitiveCNode(cnode, prim::kPrimMoveTo)
        || common::AnfAlgo::GetMoveToDstStr(cnode) != kToNpu) {
      continue;
    }
    const auto &prim = GetCNodePrimitive(cnode);
    const auto &attr_iter = prim->attrs().find(kAttrBackwardPrefetch);
    if (attr_iter == prim->attrs().end()) {
      continue;
    }
    const auto &pre_fetch_value = attr_iter->second;
    if (!pre_fetch_value->isa<UInt64Imm>()) {
      continue;
    }
    const auto pre_fetch = GetValue<uint64_t>(pre_fetch_value);
    InsertDepend(cnode, pre_fetch);
    changed = true;
  }
  return changed;
}

} // namespace opt
} // namespace mindspore