
/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include "pre_activate/pass/fuse_basic.h"
#include "pre_activate/pass/fuse_composite.h"

#include <memory>
#include <algorithm>
#include <unordered_set>

#include "operator/ops.h"
#include "utils/utils.h"
#include "utils/graph_utils.h"
#include "pre_activate/common/helper.h"
#include "session/anf_runtime_algorithm.h"
#include "vm/segment_runner.h"
#include "debug/draw.h"
#include "debug/anf_ir_dump.h"
#include "ir/func_graph_cloner.h"

namespace mindspore {
namespace opt {
namespace {
const static std::vector<PrimitivePtr>& get_fusable_basic_ops() {
  static const std::vector<PrimitivePtr> fusable_basic_ops = {prim::kPrimCast, prim::kPrimTensorAdd,
                                                     prim::kPrimMul, prim::kPrimSub, prim::kPrimExpandDims, prim::kPrimReduceSum,
                                                     prim::kPrimExpandDims
                                                     /*prim::kPrimAddN,prim::kPrimMaximum, prim::kPrimMinimum,
                                                     prim::kPrimNeg, prim::kPrimRealDiv, prim::kPrimPow, prim::kPrimSqrt, 
                                                     prim::kPrimReciprocal, prim::kPrimExpandDims, prim::kPrimReduceSum, 
                                                     prim::kPrimLessEqual*/};
  return fusable_basic_ops;
};

IncludeType IncludeFusedBasicOpForward(const AnfNodePtr& cur_node, const AnfNodePtr& node) {
  if (cur_node == node) {
    return FOLLOW;
  }
  if (!IsPrimitiveCNode(node)) {
    return EXCLUDE;
  }

  auto &fusable_basic_ops = get_fusable_basic_ops();
  bool is_fusable = std::any_of(fusable_basic_ops.begin(), fusable_basic_ops.end(),
                             [&node](const PrimitivePtr& prim) { return IsPrimitiveCNode(node, prim); });

  return is_fusable ? FOLLOW : EXCLUDE;
}

std::vector<AnfNodePtr> FindFuseCNodes(const CNodePtr& cnode) {
  auto func_graph = cnode->func_graph();
  auto mng = func_graph->manager();
  // Search fusable nodes according input direction.
  auto include_func_forward = std::bind(IncludeFusedBasicOpForward, cnode, std::placeholders::_1);
  auto used_nodes = DeepLinkedGraphSearch(cnode, include_func_forward);
  std::reverse(used_nodes.begin(), used_nodes.end());
  if (used_nodes.size() > 1) {
    used_nodes = RemoveCircle(used_nodes);
  }
  TopoSortForNodeList(used_nodes);
  return used_nodes;
}

void FuseBasic(const std::shared_ptr<session::KernelGraph>& kernel_graph, 
                                const std::vector<AnfNodePtr>& todos, 
                                std::unordered_set<AnfNodePtr>& fused_ops) {
    for (auto iter = todos.cbegin(); iter != todos.cend(); ++iter) {
    auto node = (*iter)->cast<CNodePtr>();
    if (node == nullptr) {
      continue;
    }
    if (fused_ops.count(node)) {
      continue;
    }
    auto& fusable_basic_ops = get_fusable_basic_ops();
    bool is_basic_op = std::any_of(fusable_basic_ops.begin(), fusable_basic_ops.end(),
                             [&node](const PrimitivePtr& prim) { return IsPrimitiveCNode(node, prim); });
    if (is_basic_op && kernel_graph->nodes().contains(node)) {
      auto fuse_nodes = FindFuseCNodes(node);
      if (fuse_nodes.size() > 1) {
        FuncGraphPtr fg;
        AnfNodePtrList inputs;
        AnfNodePtrList outputs;
        std::tie(fg, inputs, outputs) = compile::TransformSegmentToAnfGraph(fuse_nodes);

        auto fuse_new_node = CreateNewFuseCNode(kernel_graph, fg, inputs, outputs);

        ReplaceNewFuseCNode(kernel_graph, fuse_new_node, outputs);

        // Set composite flag
        std::string fuse_op_name = "";
        for (auto& fuse_node : fuse_nodes) {
            fuse_op_name += AnfAlgo::GetCNodePrimitive(fuse_node)->name() + "_";
        }
        fused_ops.insert(fuse_nodes.begin(), fuse_nodes.end());
        fg->set_flags(FUNC_GRAPH_FLAG_COMPOSITE, MakeValue(fuse_op_name));
      }
    }
  }
}
}  // namespace

void FuseBasic(const std::shared_ptr<session::KernelGraph>& kernel_graph) {
  MS_EXCEPTION_IF_NULL(kernel_graph);
  auto mng = kernel_graph->manager();
  if (mng == nullptr) {
    MS_LOG(ERROR) << "Graph has not mng: " << kernel_graph->ToString();
    return;
  }
  std::unordered_set<AnfNodePtr> fused_ops;
  auto todos = TopoSort(kernel_graph->get_return());
  std::reverse(todos.begin(), todos.end());
  FuseBasic(kernel_graph, todos, fused_ops);
  FuseBasic(kernel_graph, todos, fused_ops);
}
}  // namespace opt
}  // namespace mindspore
