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

#include "backend/common/pass/label_1f1b_overlap_node.h"

#include <map>
#include <string>
#include <memory>
#include <vector>
#include <set>
#include <utility>
#include "include/common/utils/anfalgo.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "mindspore/ops/op_def/framework_ops.h"
#include "mindspore/ops/op_def/array_ops.h"
#include "mindspore/ops/op_def/other_ops.h"
#include "mindspore/ops/op_def/math_op_name.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_name.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "mindspore/core/include/utils/ms_utils.h"

namespace mindspore {
namespace opt {
void LabelAll2AllInputOutput(const std::set<FuncGraphPtr> &graphs, const std::string &input_tags,
                             const std::string &output_tags) {
  for (const auto &cur_graph : graphs) {
    auto mng = cur_graph->manager();
    if (mng == nullptr) {
      auto manager = MakeManager({cur_graph}, false);
      MS_EXCEPTION_IF_NULL(manager);
      manager->AddFuncGraph(cur_graph);
      cur_graph->set_manager(manager);
    }
    auto &node_users = mng->node_users();
    auto order_cnodes = cur_graph->GetOrderedCnodes();
    CNodePtrList order_cnode_list(order_cnodes.cbegin(), order_cnodes.cend());
    CNodePtr last_cnode = nullptr;
    CNodePtr first_cnode = nullptr;
    size_t all2all_input_index = 0;
    size_t all2all_output_index = 1;
    for (const auto &cnode : order_cnode_list) {
      if (IsPrimitiveCNode(cnode, prim::kPrimMatMul) || IsPrimitiveCNode(cnode, prim::kPrimAdd)) {
        if (!first_cnode) {
          first_cnode = cnode;
        }
        last_cnode = cnode;
      }
      if (!IsPrimitiveCNode(cnode, prim::kPrimAlltoAllV) && !IsPrimitiveCNode(cnode, prim::kPrimAlltoAll) &&
          !IsPrimitiveCNode(cnode, prim::kPrimAllToAll)) {
        continue;
      }
      if (cnode->HasAttr(kAttrDuplicated)) {
        continue;
      }
      auto all2all_input_node = cnode->input(kIndex1);
      if (IsPrimitiveCNode(all2all_input_node)) {
        auto all2all_input_cnode = all2all_input_node->cast<CNodePtr>();
        all2all_input_cnode->AddAttr(input_tags, MakeValue<size_t>(all2all_input_index));
        ++all2all_input_index;
      }
      auto all2all_outputs = node_users.at(cnode);
      for (const auto &all2all_output_pair : all2all_outputs) {
        if (IsPrimitiveCNode(all2all_output_pair.first)) {
          all2all_output_pair.first->cast<CNodePtr>()->AddAttr(output_tags, MakeValue<size_t>(all2all_output_index));
        }
      }
      if (!all2all_outputs.empty()) {
        ++all2all_output_index;
      }
    }
    if (first_cnode) {
      first_cnode->AddAttr(output_tags, MakeValue<size_t>(0));
    }
    if (last_cnode) {
      last_cnode->AddAttr(input_tags, MakeValue<size_t>(all2all_input_index));
    }
  }
}

bool Label1F1BOverlapNode::Run(const FuncGraphPtr &func_graph) {
  MS_EXCEPTION_IF_NULL(func_graph);
  std::set<FuncGraphPtr> forward_graphs;
  std::set<FuncGraphPtr> backward_graphs;
  auto manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  auto node_users = manager->node_users();
  auto kernel_graph = func_graph->cast<KernelGraphPtr>();
  MS_EXCEPTION_IF_NULL(kernel_graph);
  kernel_graph->SetExecOrderByDefault();
  auto kernel_cnodes = kernel_graph->execution_order();
  std::vector<FuncGraphManagerPtr> subgraph_managers;
  for (auto &kernel_cnode : kernel_cnodes) {
    MS_EXCEPTION_IF_NULL(kernel_cnode);
    if (common::AnfAlgo::CheckPrimitiveType(kernel_cnode, prim::kPrimCallInline)) {
      if (!kernel_cnode->HasAttr(kCNodeAttr1f1bIndexFp) && !kernel_cnode->HasAttr(kCNodeAttr1f1bIndexBp)) {
        continue;
      }
      auto inline_subgraph = common::AnfAlgo::GetNodeAttr<KernelGraphPtr>(kernel_cnode, kAttrKernelGraph);
      if (inline_subgraph->has_attr("label_1f1b")) {
        continue;
      }
      if (kernel_cnode->HasAttr(kCNodeAttr1f1bIndexFp)) {
        forward_graphs.insert(inline_subgraph);
      } else {
        backward_graphs.insert(inline_subgraph);
      }
      inline_subgraph->set_attr("label_1f1b", MakeValue(true));
    }
  }
  LabelAll2AllInputOutput(forward_graphs, kCNodeAttrForwardAll2AllInput, kCNodeAttrForwardAll2AllOutput);
  LabelAll2AllInputOutput(backward_graphs, kCNodeAttrBackwardAll2AllInput, kCNodeAttrBackwardAll2AllOutput);
  return True;
}
}  // namespace opt
}  // namespace mindspore
