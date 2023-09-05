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
#include "backend/common/graph_kernel/core/shape_cluster.h"

#include <vector>
#include <algorithm>
#include <set>

#include "ir/anf.h"
#include "ir/func_graph.h"
#include "ops/shape_packet.h"
#include "ops/array_ops.h"
#include "ops/math_ops.h"
#include "ops/framework_ops.h"
#include "ops/nn_ops.h"
#include "ops/nn_optimizer_ops.h"
#include "abstract/ops/primitive_infer_map.h"
#include "include/common/debug/anf_ir_dump.h"
#include "utils/anf_utils.h"
#include "include/common/utils/anfalgo.h"
#include "backend/common/graph_kernel/graph_kernel_flags.h"
#include "backend/common/graph_kernel/core/graph_builder.h"
#include "backend/common/graph_kernel/core/graph_kernel_utils.h"

namespace mindspore::graphkernel {
bool IsShapeCalcOps(const AnfNodePtr &node) {
  if (!IsPrimitiveCNode(node, prim::kPrimShapeCalc)) {
    return false;
  }
  return GetCNodePrimitive(node)->HasAttr(kAttrFuncGraph);
}

void ResetKernelInfo(const AnfNodePtrList &nodes) {
  for (auto node : nodes) {
    auto kernel_info = node->kernel_info();
    if (kernel_info == nullptr) {
      continue;
    }
    auto runtime_cache = kernel_info->runtime_cache();
    runtime_cache.runtime_cache().reset();
  }
}

std::vector<PrimitivePtr> ShapeCluster::GetClusterableOpList() {
  std::vector<PrimitivePtr> packable_ops_list = {
    prim::kPrimAbs,       prim::kPrimAdd,       prim::kPrimCast,   prim::kPrimExp,         prim::kPrimLog,
    prim::kPrimMaximum,   prim::kPrimMinimum,   prim::kPrimMul,    prim::kPrimNeg,         prim::kPrimPow,
    prim::kPrimRealDiv,   prim::kPrimSqrt,      prim::kPrimSub,    prim::kPrimReshape,     prim::kPrimReduceSum,
    prim::kPrimReduceMin, prim::kPrimReduceMax, prim::kPrimMatMul, prim::kPrimBatchMatMul, prim::kPrimBiasAdd,
    prim::kPrimReLU};
  return packable_ops_list;
}

bool ShapeCluster::IsClusterableOp(const AnfNodePtr &node) {
  if (IsShapeCalcOps(node)) {
    return true;
  }
  bool node_in_oplist = std::any_of(op_list_.begin(), op_list_.end(),
                                    [&node](const PrimitivePtr &prim) { return IsPrimitiveCNode(node, prim); });
  if (!node_in_oplist || !common::AnfAlgo::IsDynamicShape(node)) {
    return false;
  }
  return true;
}

void ShapeCluster::PostProcess(const AnfNodePtr &node) const {
  auto func_graph = GetCNodeFuncGraph(node);
  MS_EXCEPTION_IF_NULL(func_graph);
  auto parameters = func_graph->parameters();

  auto manager = func_graph->manager();
  if (manager == nullptr) {
    manager = Manage(func_graph, true);
    func_graph->set_manager(manager);
  }
  MS_EXCEPTION_IF_NULL(manager);
  const NodeUsersMap &users = manager->node_users();
  std::set<int64_t> param_depends;
  for (size_t i = 0; i < parameters.size(); ++i) {
    if (param_depends.count(i) > 0) {
      continue;
    }
    const auto &iter = users.find(parameters[i]);
    if (iter == users.end() || iter->second.empty()) {
      continue;
    }
    for (const auto &[user, input_idx] : iter->second) {
      MS_EXCEPTION_IF_CHECK_FAIL(AnfUtils::IsRealKernel(user),
                                 "Parameter users in ShapePacket should be a real kernel!");
      MS_EXCEPTION_IF_CHECK_FAIL(input_idx > 0, "User index should be grater than 0!");
      auto cnode = user->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(cnode);
      auto depend_list = abstract::GetValueDependArgIndices(cnode);
      if (depend_list.count(input_idx - 1) > 0) {
        param_depends.insert(i);
      }
    }
  }

  std::vector<int64_t> param_depends_vec(param_depends.begin(), param_depends.end());

  if (!common::AnfAlgo::IsDynamicShape(node)) {
    MS_EXCEPTION_IF_CHECK_FAIL(!param_depends_vec.empty(),
                               "ShapePacket should be value dpend in inputs for not dynamic!");
    common::AnfAlgo::SetNodeAttrSafely(kAttrInputIsDynamicShape, MakeValue(true), node);
  }
  common::AnfAlgo::SetNodeAttrSafely(kAttrDependIndices, MakeValue(param_depends_vec), node);
}

void ShapeCluster::CreateFuncGraph(const FuncGraphPtr &func_graph, const std::vector<size_t> &nodes_id) {
  AnfNodePtrList old_nodes;
  (void)std::transform(nodes_id.begin(), nodes_id.end(), std::back_inserter(old_nodes),
                       [this](size_t id) { return this->nodes_[id]; });
  // Reset the runtime cache for.
  ResetKernelInfo(old_nodes);
  auto new_node = ReplaceNodesWithShapePacketNode(old_nodes, func_graph, "integrated_kernel");
  PostProcess(new_node);
}

bool ShapeCluster::Run(const FuncGraphPtr &func_graph) {
  auto mng = func_graph->manager();
  MS_EXCEPTION_IF_NULL(mng);
  Init(func_graph);
  bool changed = Process(func_graph);
  if (changed) {
    mng->RemoveRoots();
    mng->KeepRoots({func_graph});
  }
  Clean();
  return changed;
}

bool ConvertCallToPrim::Run(const FuncGraphPtr &func_graph) {
  auto mng = func_graph->manager();
  MS_EXCEPTION_IF_NULL(mng);
  bool changed = false;
  auto todos = TopoSort(func_graph->output());
  for (auto node : todos) {
    auto sub_fg = GetCNodeFuncGraph(node);
    if (sub_fg != nullptr && sub_fg->has_attr(fg_name_)) {
      AnfNodePtrList new_inputs = node->cast<CNodePtr>()->inputs();
      auto new_prim = std::make_shared<Primitive>(prim_name_, sub_fg->attrs());
      new_inputs[0] = NewValueNode(new_prim);
      new_prim->AddAttr(kAttrFuncGraph, sub_fg);
      auto newnode = func_graph->NewCNode(new_inputs);
      newnode->CloneCNodeInfo(node->cast<CNodePtr>());
      mng->Replace(node, newnode);
      changed = true;
    }
  }
  return changed;
}
}  // namespace mindspore::graphkernel
