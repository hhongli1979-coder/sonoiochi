/**
 * Copyright 2021-2023 Huawei Technologies Co., Ltd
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

#include "backend/common/graph_kernel/adapter/graph_kernel_expander_cloud.h"
#include <unordered_map>
#include "mindspore/core/ops/random_ops.h"
#include "mindspore/core/ops/nn_optimizer_ops.h"
#include "mindspore/core/ops/nn_ops.h"
#include "mindspore/core/ops/math_ops.h"
#include "mindspore/core/ops/lite_ops.h"
#include "mindspore/core/ops/comparison_ops.h"
#include "mindspore/core/ops/array_ops.h"
#include "mindspore/core/ops/framework_ops.h"
#include "include/common/utils/anfalgo.h"
#include "utils/ms_context.h"
#include "backend/common/graph_kernel/graph_kernel_flags.h"
#include "backend/common/graph_kernel/core/graph_kernel_utils.h"
namespace mindspore::graphkernel {
namespace {
// node name: (static shape flag, dynamic shape flag)
// the flag specifies the scenarios in which a node can be expanded
static std::unordered_map<std::string, OpFlag> expand_ops = {
  {"Adam", {kCpu, kDisable}},
  {"AdamWeightDecay", {kGpu, kDisable}},
  {"AddN", {kAll, kDvm}},
  {"ArgMaxWithValue", {kGpu, kDisable}},
  {"ArgMinWithValue", {kGpu, kDisable}},
  {"AssignAdd", {(kAll ^ kDvm), kDisable}},
  {"BatchMatMul", {kGpu, kDisable}},
  {"BiasAddGrad", {kGpu | kCpu, kDisable}},
  {"BiasAdd", {kGpu | kCpu, kDisable}},
  {"ClipByNormNoDivSum", {kAscend, kDvm}},
  {"DropoutGrad", {kGpu, kDisable}},
  {"Dropout", {kGpu, kDisable}},
  {"EqualCount", {kGpu, kDisable}},
  {"Erfc", {kGpu, kDisable}},
  {"ExpandDims", {kGpu | kCpu, kDisable}},
  {"FusedMulAdd", {kAscend, kDvm}},
  {"GeLUGrad", {kAll, kDvm}},
  {"Gelu", {kAll, kDvm}},
  {"GeLU", {kAll, kDvm}},
  {"Identity", {kGpu, kDisable}},
  {"LambApplyOptimizerAssign", {kAkgAscend, kDisable}},
  {"LambApplyWeightAssign", {kAkgAscend, kDisable}},
  {"LayerNormGrad", {kGpu, kDisable}},
  {"LayerNorm", {kGpu, kDisable}},
  {"LogSoftmaxGrad", {kGpu, kDisable}},
  {"LogSoftmax", {kGpu, kDisable}},
  {"MatMul", {kGpu, kDisable}},
  {"MaximumGrad", {kGpu | kCpu, kDisable}},
  {"MinimumGrad", {kGpu | kCpu, kDisable}},
  {"OnesLike", {kGpu | kCpu, kDisable}},
  {"ReduceMean", {kGpu, kDisable}},
  {"ReluGrad", {kGpu, kDisable}},
  {"ReLU", {kGpu | kCpu, kDisable}},
  {"RsqrtGrad", {kDvm, kDvm}},
  {"SigmoidCrossEntropyWithLogitsGrad", {kGpu, kDisable}},
  {"SigmoidCrossEntropyWithLogits", {kGpu, kDisable}},
  {"SigmoidGrad", {kGpu | kDvm, kDvm}},
  {"Sigmoid", {kGpu | kDvm, kDvm}},
  {"Slice", {kGpu, kDisable}},
  {"SoftmaxCrossEntropyWithLogits", {kGpu, kDisable}},
  {"Softmax", {kGpu, kDisable}},
  {"SoftplusGrad", {kCpu, kDisable}},
  {"Softplus", {kCpu, kDisable}},
  {"SqrtGrad", {kAll, kDvm}},
  {"SquaredDifference", {kGpu, kDisable}},
  {"Square", {kAll, kDvm}},
  {"SquareSumAll", {kGpu, kDisable}},
  {"Squeeze", {kGpu, kDisable}},
  {"StandardNormal", {kGpu, kDisable}},
  {"TanhGrad", {kCpu, kDisable}},
  {"Tile", {kAll, kDvm}},
};

bool DvmSupported(const AnfNodePtr &node) {
  if (IsPrimitiveCNode(node, prim::kPrimAddN)) {
    constexpr auto max_input_num = 10;
    auto input_num = common::AnfAlgo::GetInputTensorNum(node);
    if (input_num > max_input_num) {
      return false;
    }
  }
  auto cb = Callback::Instance();
  MS_EXCEPTION_IF_NULL(cb);
  auto node_output_type = cb->GetOutputType(node, 0);
  return (node_output_type == kNumberTypeFloat16 || node_output_type == kNumberTypeFloat32);
}
}  // namespace

GraphKernelExpanderCloud::GraphKernelExpanderCloud() {
  const auto &flags = GraphKernelFlags::GetInstance();
  for (const auto &op : flags.enable_expand_ops_only) {
    (void)enable_expand_ops_only_.insert(op);
  }
  for (const auto &op : flags.enable_expand_ops) {
    (void)enable_expand_ops_.insert(op);
  }
  for (const auto &op : flags.disable_expand_ops) {
    (void)disable_expand_ops_.insert(op);
  }
}

uint64_t GraphKernelExpanderCloud::GetFlag(const AnfNodePtr &node) const {
  auto node_name = common::AnfAlgo::GetCNodeName(node);
  if (!enable_expand_ops_only_.empty()) {
    if (enable_expand_ops_only_.find(node_name) != enable_expand_ops_only_.end()) {
      return kAll;
    }
    return kDisable;
  }
  if (enable_expand_ops_.find(node_name) != enable_expand_ops_.end()) {
    return kAll;
  }
  if (disable_expand_ops_.find(node_name) != disable_expand_ops_.end()) {
    return kDisable;
  }
  auto iter = expand_ops.find(node_name);
  if (iter == expand_ops.end()) {
    return kDisable;
  }
  return (common::AnfAlgo::IsDynamicShape(node) ? iter->second.second : iter->second.first);
}

bool GraphKernelExpanderCloud::CanExpand(const CNodePtr &node) const {
  bool is_dvm = (GraphKernelFlags::GetInstance().kernel_generator == "DVM");
  if (IsComplexOp(node) && !is_dvm) {
    return true;
  }
  // nodes not in list can not be expanded
  auto flag = GetFlag(node);
  if (GkUtils::IsKeepBasic(flag)) {
    return false;
  }
  if (is_dvm && !DvmSupported(node)) {
    return false;
  }
  bool enable_dynshape_expander = GraphKernelFlags::GetInstance().enable_dynamic_shape_fusion;
  if (enable_dynshape_expander) {
    if (common::AnfAlgo::IsDynamicRankNode(node)) {
      return false;
    }
  } else if (common::AnfAlgo::IsDynamicShape(node)) {
    return false;
  }
  return true;
}

ExpanderPtr GraphKernelExpanderCloud::InitExpander(const AnfNodePtr &node) {
  auto e = GetExpander(node, std::make_shared<LitegraphExpander>(Callback::Instance()));
  return e;
}
}  // namespace mindspore::graphkernel
