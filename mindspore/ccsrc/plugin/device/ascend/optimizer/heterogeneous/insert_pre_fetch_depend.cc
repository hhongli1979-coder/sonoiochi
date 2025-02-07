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
  kernel_graph_->SetExecOrderByDefault();
  MakeExecOrderCache();
}

void InsertPreFetchDepend::MakeExecOrderCache() {
  const auto &execution_order = kernel_graph_->execution_order();
  for (size_t i = 0; i < execution_order.size(); ++i) {
    exec_order_cache_[execution_order[i]] = i;
  }
}

void InsertPreFetchDepend::InsertDepend(const CNodePtr &move_to_node, const CNodePtr &bw_node, uint64_t prefetch) {
  MS_EXCEPTION_IF_NULL(move_to_node);
  MS_EXCEPTION_IF_NULL(bw_node);
  const auto bw_node_exec_order = exec_order_cache_[bw_node];
  const auto pre_exec_order = prefetch + 1 < bw_node_exec_order ? bw_node_exec_order - 1 - prefetch : 0;
  const auto post_exec_order = prefetch + 1 < bw_node_exec_order ? bw_node_exec_order - prefetch : 1;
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
  HashSet<CNodePtr> swap_in_nodes;
  for (size_t i = 0; i < execution_order.size(); ++i) {
    const auto &node = execution_order[i];
    MS_ERROR_IF_NULL(node);
    const auto& inputs = node->inputs();
    for (ssize_t j = 1; j < inputs.size(); ++j) {
      const auto &input = common::AnfAlgo::VisitKernelWithReturnType(inputs[j], kIndex0);
      if (!input.first->isa<CNode>()) {
        continue;
      }
      const auto &move_to_node = input.first->cast<CNodePtr>();
      if (!IsPrimitiveCNode(move_to_node, prim::kPrimMoveTo)
          || common::AnfAlgo::GetMoveToDstStr(move_to_node) != kToNpu) {
        continue;
      }
      const auto &prim = GetCNodePrimitive(move_to_node);
      const auto &attr_iter = prim->attrs().find(kAttrBackwardPrefetch);
      if (attr_iter == prim->attrs().end()) {
        continue;
      }
      const auto &pre_fetch_value = attr_iter->second;
      if (!pre_fetch_value->isa<UInt64Imm>()) {
        continue;
      }
      const auto pre_fetch = GetValue<uint64_t>(pre_fetch_value);
      // Record the first node which use the swap in result.
      const auto iter = swap_in_nodes.find(move_to_node);
      if (iter == swap_in_nodes.end()) {
        InsertDepend(move_to_node, execution_order[i], pre_fetch);
        changed = true;
        swap_in_nodes.insert(move_to_node);
      }
    }
  }
  return changed;
}

} // namespace opt
} // namespace mindspore