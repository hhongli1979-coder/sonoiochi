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
#include "backend/common/graph_kernel/core/dynamic_kernel_cluster.h"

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
#include "backend/common/graph_kernel/core/convert_op_input_attr.h"

namespace mindspore::graphkernel {
std::vector<PrimitivePtr> DynamicKernelCluster::GetClusterableOpList() {
  std::vector<PrimitivePtr> clusterable_ops_with_level = {
    prim::kPrimAbs,       prim::kPrimAdd,       prim::kPrimCast,   prim::kPrimExp,        prim::kPrimLog,
    prim::kPrimMaximum,   prim::kPrimMinimum,   prim::kPrimMul,    prim::kPrimNeg,        prim::kPrimPow,
    prim::kPrimRealDiv,   prim::kPrimSqrt,      prim::kPrimSub,    prim::kPrimReshape,    prim::kPrimReduceSum,
    prim::kPrimReduceMin, prim::kPrimReduceMax, prim::kPrimMatMul, prim::kPrimBatchMatMul, prim::kPrimBiasAdd, prim::kPrimReLU};
  return clusterable_ops_with_level;
}

bool DynamicKernelCluster::IsClusterableOp(const AnfNodePtr &node) {
  bool node_in_oplist = std::any_of(op_list_.begin(), op_list_.end(),
                                    [&node](const PrimitivePtr &prim) { return IsPrimitiveCNode(node, prim); });
  if (!node_in_oplist || !common::AnfAlgo::IsDynamicShape(node) || common::AnfAlgo::IsDynamicRankNode(node)) {
    return false;
  }
  if (!ConvertOpUtils::CanConvertInputToAttr(node)) {
    return false;
  }
  return true;
}

bool DynamicKernelCluster::Run(const FuncGraphPtr &func_graph) {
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

}  // namespace mindspore::graphkernel
