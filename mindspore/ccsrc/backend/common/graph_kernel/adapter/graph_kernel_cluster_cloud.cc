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
#include "backend/common/graph_kernel/adapter/graph_kernel_cluster_cloud.h"
#include <set>
#include <unordered_map>
#include "mindspore/core/ops/sequence_ops.h"
#include "mindspore/core/ops/nn_optimizer_ops.h"
#include "mindspore/core/ops/nn_ops.h"
#include "mindspore/core/ops/math_ops.h"
#include "mindspore/core/ops/lite_ops.h"
#include "mindspore/core/ops/comparison_ops.h"
#include "mindspore/core/ops/array_ops.h"
#include "mindspore/core/ops/framework_ops.h"
#include "ir/graph_utils.h"
#include "include/common/utils/anfalgo.h"
#include "utils/anf_utils.h"
#include "utils/ms_context.h"
#include "utils/file_utils.h"
#include "backend/common/graph_kernel/graph_kernel_flags.h"
#include "backend/common/graph_kernel/core/graph_kernel_callback.h"
#include "backend/common/graph_kernel/core/graph_kernel_utils.h"
#include "backend/common/graph_kernel/core/value_depend_op_utils.h"

namespace mindspore::graphkernel {
namespace {
// node name: (static shape flag, dynamic shape flag)
// the flag specifies the scenarios in which a node can be clustered
static std::unordered_map<std::string, OpFlag> cluster_ops = {
  {"Abs", {kAll, kDvm}},
  {"Acosh", {kGpu, kDisable}},
  {"ACos", {kGpu, kDisable}},
  {"Add", {kAll, kDvm}},
  {"Asinh", {kGpu, kDisable}},
  {"Asin", {kGpu, kDisable}},
  {"Assign", {kGpu, kDisable}},
  {"Atan2", {kGpu, kDisable}},
  {"Atan", {kGpu, kDisable}},
  {"BroadcastTo", {kDvm, kDvm}},
  {"Cast", {kAll, kDvm}},
  {"Cos", {kGpu, kDisable}},
  {"CumSum", {kGpu, kDisable}},
  {"Div", {kGpu | kDvm, kDvm}},
  {"Equal", {kAll, kDvm}},
  {"Erf", {kGpu, kDisable}},
  {"Exp", {kAll, kDvm}},
  {"Expm1", {kGpu, kDisable}},
  {"FloorDiv", {kGpu, kDisable}},
  {"Floor", {kGpu, kDisable}},
  {"FloorMod", {kGpu, kDisable}},
  {"GreaterEqual", {kGpu | kDvm, kDvm}},
  {"Greater", {kGpu | kDvm, kDvm}},
  {"IsFinite", {kGpu, kDisable}},
  {"IsInf", {kGpu, kDisable}},
  {"IsNan", {kGpu, kDisable}},
  {"LessEqual", {kGpu | kCpu | kDvm, kDvm}},
  {"Less", {kGpu | kCpu | kDvm, kDvm}},
  {"LogicalAnd", {kGpu | kDvm, kDvm}},
  {"LogicalNot", {kGpu | kCpu | kDvm, kDvm}},
  {"LogicalOr", {kGpu | kDvm, kDvm}},
  {"Log", {kAll, kDvm}},
  {"Maximum", {kAll, kDvm}},
  {"Minimum", {kAll, kDvm}},
  {"Mod", {kGpu | kCpu, kDisable}},
  {"Mul", {kAll, kDvm}},
  {"Neg", {kAll, kDvm}},
  {"NotEqual", {kGpu | kDvm, kDvm}},
  {"OneHot", {kGpu, kDisable}},
  {"Pow", {kAll, kDvm}},
  {"RealDiv", {kAll, kDvm}},
  {"Reciprocal", {kAll, kDvm}},
  {"ReduceMax", {kGpu | kCpu, kDisable}},
  {"ReduceMin", {kGpu, kDisable}},
  {"ReduceSum", {kGpu | kCpu, kDisable}},
  {"Reshape", {kGpu | kCpu, kDisable}},
  {"Round", {kGpu | kCpu, kDisable}},
  {"Rsqrt", {kAll, kDvm}},
  {"Select", {kGpu | kCpu, kDisable}},
  {"Sign", {kGpu, kDisable}},
  {"Sin", {kGpu, kDisable}},
  {"Sqrt", {kAll, kDvm}},
  {"StridedSlice", {kGpu, kDisable}},
  {"Sub", {kAll, kDvm}},
  {"Tanh", {kAll, kDisable}},
  {"Transpose", {kGpu | kCpu, kDisable}},
};

bool DvmSupported(const AnfNodePtr &node) {
  auto cb = Callback::Instance();
  MS_EXCEPTION_IF_NULL(cb);
  auto node_output_type = cb->GetOutputType(node, 0);
  // cast op
  if (IsPrimitiveCNode(node, prim::kPrimCast)) {
    static std::set<TypeId> supported_types{kNumberTypeFloat16, kNumberTypeFloat32, kNumberTypeBool, kNumberTypeInt32};
    auto node_input_type = cb->GetInputType(node, 0);
    return !(supported_types.find(node_input_type) == supported_types.end() ||
             supported_types.find(node_output_type) == supported_types.end());
  }
  // special format
  auto input_num = AnfUtils::GetInputTensorNum(node);
  if (input_num > 0) {
    bool has_special_format = false;
    auto is_dynamic = common::AnfAlgo::IsDynamicShape(node);
    auto base_format = cb->GetInputFormat(node, 0);
    for (size_t i = 0; i < input_num; ++i) {
      auto input_format = cb->GetInputFormat(node, i);
      if (!has_special_format &&
          (input_format.find("FRACTAL") != std::string::npos || input_format.find("C0") != std::string::npos)) {
        has_special_format = true;
      }
      if (has_special_format) {
        if (input_format != base_format) {
          // mixed special format and default format is not supported, because extra Reshape/TransData is needed
          return false;
        }
        if (is_dynamic) {
          // dvm kernel infer shape use inputs device shape, but the output abstract shape inferred from device shape is
          // not unique if some shape value are not a multiple of 16
          MS_LOG(DEBUG) << "skip node: " << node->fullname_with_scope()
                        << " because only default format is supported in dynamic shape";
          return false;
        }
      }
    }
  }
  // compare op
  static std::vector<PrimitivePtr> compare_ops{prim::kPrimEqual,        prim::kPrimNotEqual, prim::kPrimGreater,
                                               prim::kPrimGreaterEqual, prim::kPrimLess,     prim::kPrimLessEqual};
  if (std::any_of(compare_ops.begin(), compare_ops.end(),
                  [&node](const PrimitivePtr &prim) { return IsPrimitiveCNode(node, prim); })) {
    auto node_input_type = cb->GetInputType(node, 0);
    return (node_input_type == kNumberTypeFloat16 || node_input_type == kNumberTypeFloat32);
  }
  // logical op
  static std::vector<PrimitivePtr> logical_ops{prim::kPrimLogicalAnd, prim::kPrimLogicalOr, prim::kPrimLogicalNot,
                                               prim::kPrimLogicalXor};
  if (std::any_of(logical_ops.begin(), logical_ops.end(),
                  [&node](const PrimitivePtr &prim) { return IsPrimitiveCNode(node, prim); })) {
    return (node_output_type == kNumberTypeBool);
  }
  // other op
  return (node_output_type == kNumberTypeFloat16 || node_output_type == kNumberTypeFloat32);
}

bool CheckDataType(const AnfNodePtr &node) {
  auto cb = Callback::Instance();
  MS_EXCEPTION_IF_NULL(cb);
  // if node's output type is complex64 or complex128, cannot be added to the cluster list.
  auto node_output_type = cb->GetOutputType(node, 0);
  if (node_output_type == kNumberTypeComplex64 || node_output_type == kNumberTypeComplex128) {
    return false;
  }
  if (IsPrimitiveCNode(node, prim::kPrimCast)) {
    auto node_input_type = cb->GetInputType(node, 0);
    if ((node_input_type == kNumberTypeComplex64) || (node_input_type == kNumberTypeComplex128)) {
      return false;
    }
  }
  return true;
}

void RecordFormat(const AnfNodePtr &node) {
  if (IsPrimitiveCNode(node, prim::kPrimReshape)) {
    auto cb = Callback::Instance();
    MS_EXCEPTION_IF_NULL(cb);
    auto output_format = cb->GetOutputFormat(node, 0);
    if (output_format != kOpFormat_DEFAULT) {
      auto primitive = GetCNodePrimitive(node);
      MS_EXCEPTION_IF_NULL(primitive);
      primitive = primitive->Clone();
      // format attr used by ReshapeOp::InferFormat
      primitive->AddAttr("format", MakeValue(output_format));
      auto cnode = node->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(cnode);
      cnode->set_input(kAnfPrimitiveIndex, NewValueNode(primitive));
    }
  }
}
}  // namespace

StaticShapeCluster::StaticShapeCluster() {
  const auto &flags = GraphKernelFlags::GetInstance();
  for (const auto &op : flags.enable_cluster_ops_only) {
    (void)enable_cluster_ops_only_.insert(op);
  }
  for (const auto &op : flags.enable_cluster_ops) {
    (void)enable_cluster_ops_.insert(op);
  }
  for (const auto &op : flags.disable_cluster_ops) {
    (void)disable_cluster_ops_.insert(op);
  }
}

uint64_t StaticShapeCluster::GetFlag(const AnfNodePtr &node) const {
  auto node_name = common::AnfAlgo::GetCNodeName(node);
  if (!enable_cluster_ops_only_.empty()) {
    if (enable_cluster_ops_only_.find(node_name) != enable_cluster_ops_only_.end()) {
      return kAll;
    }
    return kDisable;
  }
  if (enable_cluster_ops_.find(node_name) != enable_cluster_ops_.end()) {
    return kAll;
  }
  if (disable_cluster_ops_.find(node_name) != disable_cluster_ops_.end()) {
    return kDisable;
  }
  auto iter = cluster_ops.find(node_name);
  if (iter == cluster_ops.end()) {
    return kDisable;
  }
  return (common::AnfAlgo::IsDynamicShape(node) ? iter->second.second : iter->second.first);
}

bool StaticShapeCluster::IsClusterableOp(const AnfNodePtr &node) {
  if (AnfUtils::IsGraphKernel(node)) {
    auto sub_graph = GetCNodeFuncGraph(node);
    if (auto type = sub_graph->get_attr("composite_type")) {
      if (GetValue<std::string>(type) == "inplace_assign_builder") {
        return false;
      }
    }
    return true;
  }
  if (GkUtils::IsKeepBasicNode(node)) {
    return false;
  }
  // nodes not in list can not be clustered
  auto flag = GetFlag(node);
  if (GkUtils::IsKeepBasic(flag)) {
    return false;
  }
  if (GraphKernelFlags::GetInstance().kernel_generator == "DVM") {
    // dvm specific check
    if (!DvmSupported(node)) {
      return false;
    }
  } else if (common::AnfAlgo::IsDynamicShape(node) || !CheckDataType(node)) {
    return false;
  }
  if (!ValueDependOpUtils::IsConstInput(node)) {
    return false;
  }
  RecordFormat(node);
  return true;
}

std::vector<PrimitivePtr> DynamicShapeCluster::GetClusterableOpList() {
  std::vector<PrimitivePtr> clusterable_ops_with_level = {
    prim::kPrimAbs,       prim::kPrimAdd,       prim::kPrimCast,    prim::kPrimExp,     prim::kPrimLog,
    prim::kPrimMaximum,   prim::kPrimMinimum,   prim::kPrimMul,     prim::kPrimNeg,     prim::kPrimPow,
    prim::kPrimRealDiv,   prim::kPrimSqrt,      prim::kPrimSub,     prim::kPrimReshape, prim::kPrimReduceSum,
    prim::kPrimReduceMin, prim::kPrimReduceMax, prim::kPrimBiasAdd, prim::kPrimMatMul,  prim::kPrimBatchMatMul,
    prim::kPrimTranspose};
  return clusterable_ops_with_level;
}

bool DynamicShapeCluster::IsClusterableOp(const AnfNodePtr &node) {
  bool node_in_oplist = std::any_of(op_list_.begin(), op_list_.end(),
                                    [&node](const PrimitivePtr &prim) { return IsPrimitiveCNode(node, prim); });
  if (!node_in_oplist || !common::AnfAlgo::IsDynamicShape(node) || common::AnfAlgo::IsDynamicRankNode(node)) {
    return false;
  }
  if (GkUtils::IsKeepBasicNode(node)) {
    return false;
  }
  if (!ValueDependOpUtils::IsConstInput(node)) {
    return false;
  }
  return true;
}

bool DynamicShapeCluster::Run(const FuncGraphPtr &func_graph) {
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
