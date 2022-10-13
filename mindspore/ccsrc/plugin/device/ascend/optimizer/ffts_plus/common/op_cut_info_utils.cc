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

#include "plugin/device/ascend/optimizer/ffts_plus/common/op_cut_info_utils.h"
#include <string>
#include <vector>
#include <map>
#include <unordered_set>
#include <unordered_map>
#include <memory>
#include <utility>
#include <algorithm>
#include <nlohmann/json.hpp>
#include "base/base.h"
#include "ir/anf.h"
#include "ir/dtype/type_id.h"
#include "ir/graph_utils.h"
#include "include/common/utils/utils.h"
#include "include/common/utils/anfalgo.h"
#include "utils/anf_utils.h"
#include "ops/core_ops.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "plugin/device/ascend/kernel/tbe/tbe_kernel_mod.h"
#include "plugin/device/ascend/kernel/tbe/tiling/op_tiling_adapter.h"
#include "plugin/device/ascend/kernel/tbe/slice_util/op_slice_json.h"
#include "graph/operator_factory_impl.h"
#include "graph/utils/op_desc_utils.h"

namespace mindspore {
namespace opt {
const std::unordered_set<::ge::AxisType> kSplitCutAxisTypeSet = {::ge::AxisType::ELEMENTWISE, ::ge::AxisType::TRANSPOSE,
                                                                 ::ge::AxisType::SLIDINGWINDOW};
const std::unordered_set<::ge::AxisType> kReduceCutAxisTypeSet = {
  ::ge::AxisType::REDUCESUM, ::ge::AxisType::REDUCEMAX, ::ge::AxisType::REDUCEMIN, ::ge::AxisType::REDUCEMEAN};
const std::unordered_map<::ge::AxisType, OpReduceType> kReduceAxisTypeMap = {
  {::ge::AxisType::REDUCESUM, fe::REDUCE_ADD},
  {::ge::AxisType::REDUCEMAX, fe::REDUCE_MAX},
  {::ge::AxisType::REDUCEMIN, fe::REDUCE_MIN},
  {::ge::AxisType::REDUCEMEAN, fe::REDUCE_MEAN}};

std::optional<::ge::AxisTypeInfo> OpCutInfoUtils::MatchAxisTypeInfo(const std::vector<::ge::CutInfo> &input_cut_tensors,
                                                                    const CutPlan &cut_plan,
                                                                    const ::ge::AxisTypeInfo &axis_type_tmp) {
  if (std::any_of(input_cut_tensors.cbegin(), input_cut_tensors.cend(),
                  [&cut_plan](const ::ge::CutInfo &input_cut_tensor) {
                    return std::any_of(cut_plan.in_tensor_cuts.cbegin(), cut_plan.in_tensor_cuts.cend(),
                                       [&input_cut_tensor](const TensorCut &in_tensor_cut) {
                                         return input_cut_tensor.first == in_tensor_cut.tensor_idx &&
                                                input_cut_tensor.second == in_tensor_cut.axes;
                                       });
                  })) {
    return std::optional<::ge::AxisTypeInfo>(axis_type_tmp);
  }
  return std::nullopt;
}

std::optional<::ge::AxisTypeInfo> OpCutInfoUtils::GetUsedAxisTypeInfo(const CNodePtr &node, const CutPlan &cut_plan) {
  std::vector<::ge::AxisTypeInfo> axis_type_infos = GetAxisTypeInfo(node);
  for (const auto &axis_type_tmp : axis_type_infos) {
    auto input_cut_tensors = axis_type_tmp.GetRelateInputs();
    if (input_cut_tensors.size() != cut_plan.in_tensor_cuts.size()) {
      continue;
    }
    auto axis_type_info = MatchAxisTypeInfo(input_cut_tensors, cut_plan, axis_type_tmp);
    if (axis_type_info.has_value()) {
      return axis_type_info;
    }
  }
  return std::nullopt;
}

bool OpCutInfoUtils::SetSplitAxisInfoToCalcInfo(const ::ge::AxisTypeInfo &axis_type_info,
                                                const OpCalcInfoPtr &op_calc_info) {
  AxisSplitMap split_map;
  (void)split_map.Initialize();
  auto input_cut_tensors = axis_type_info.GetRelateInputs();
  auto output_cut_tensors = axis_type_info.GetRelateOutputs();
  if (input_cut_tensors.empty() || output_cut_tensors.empty()) {
    MS_LOG(WARNING) << "Input or output cut tensor is empty in axis type info.";
    return false;
  }

  for (auto relate_input : input_cut_tensors) {
    InputSplitInfo input_split_info;
    (void)input_split_info.Initialize();
    input_split_info.SetIndex(relate_input.first);
    input_split_info.SetAxis(relate_input.second);
    split_map.AddInputSplitInfo(input_split_info);
  }
  for (auto relate_output : output_cut_tensors) {
    OutputSplitInfo output_split_info;
    (void)output_split_info.Initialize();
    output_split_info.SetIndex(relate_output.first);
    output_split_info.SetAxis(relate_output.second);
    split_map.AddOutputSplitInfo(output_split_info);
  }
  op_calc_info->AddAxisSplitMap(split_map);
  return true;
}

bool OpCutInfoUtils::SetReduceAxisInfoToCalcInfo(const ::ge::AxisTypeInfo &axis_type_info,
                                                 const OpCalcInfoPtr &op_calc_info) {
  AxisReduceMap reduce_map;
  (void)reduce_map.Initialize();
  auto input_cut_tensors = axis_type_info.GetRelateInputs();
  auto output_cut_tensors = axis_type_info.GetRelateOutputs();
  if (input_cut_tensors.empty() || output_cut_tensors.empty()) {
    MS_LOG(WARNING) << "Input or output cut tensor is empty in axis type info.";
    return false;
  }

  for (auto relate_input : input_cut_tensors) {
    InputReduceInfo input_reduce_info;
    (void)input_reduce_info.Initialize();
    input_reduce_info.SetIndex(relate_input.first);
    input_reduce_info.SetAxis(relate_input.second);
    reduce_map.AddInputReduceInfo(input_reduce_info);
  }
  for (auto relate_output : output_cut_tensors) {
    OutputReduceInfo output_reduce_info;
    (void)output_reduce_info.Initialize();
    output_reduce_info.SetIndex(relate_output.first);
    if (kReduceAxisTypeMap.find(axis_type_info.GetAxisType()) == kReduceAxisTypeMap.end()) {
      MS_LOG(WARNING) << "Can not find axis type " << axis_type_info.GetAxisType();
      return false;
    }
    auto slice_reduce_type = kReduceAxisTypeMap.at(axis_type_info.GetAxisType());
    output_reduce_info.SetReduceType(slice_reduce_type);
    reduce_map.AddOutputReduceInfo(output_reduce_info);
  }
  op_calc_info->AddAxisReduceMap(reduce_map);
  return true;
}

bool OpCutInfoUtils::ConvertAxisTypeInfoToCalcInfo(const std::vector<::ge::AxisTypeInfo> &axis_type_infos,
                                                   const OpCalcInfoPtr &op_calc_info) {
  for (const auto &axis_type_info : axis_type_infos) {
    if (kSplitCutAxisTypeSet.find(axis_type_info.GetAxisType()) != kSplitCutAxisTypeSet.cend()) {
      if (!SetSplitAxisInfoToCalcInfo(axis_type_info, op_calc_info)) {
        MS_LOG(WARNING) << "Split node convert axis type info to new op slice info failed.";
        return false;
      }
    } else if (kReduceCutAxisTypeSet.find(axis_type_info.GetAxisType()) != kReduceCutAxisTypeSet.cend()) {
      if (!SetReduceAxisInfoToCalcInfo(axis_type_info, op_calc_info)) {
        MS_LOG(WARNING) << "Reduce node convert axis type info to new op slice info failed.";
        return false;
      }
    }
  }
  return true;
}

std::vector<::ge::AxisTypeInfo> OpCutInfoUtils::GetAxisTypeInfo(const CNodePtr &node) {
  std::vector<::ge::AxisTypeInfo> axis_type_infos;
  // create ge operator
  ::ge::ComputeGraphPtr ge_graph = std::make_shared<::ge::ComputeGraph>("default");
  device::tiling::OpTilingCalculateAdapter op_converter;
  AnfAlgo::SetKernelMod(std::make_shared<kernel::TbeKernelMod>(std::make_shared<kernel::KernelPack>()), node.get());
  auto ge_op = op_converter.AnfNodeToGeOperatorAdapter(node, &ge_graph, std::map<uint32_t, tensor::TensorPtr>{}, "");
  AnfAlgo::SetKernelMod(nullptr, node.get());

  auto infer_axis_type_func = ::ge::OperatorFactoryImpl::GetInferAxisTypeInfoFunc(ge_op.GetOpType());
  if (infer_axis_type_func != nullptr) {
    (void)infer_axis_type_func(ge_op, axis_type_infos);
  }
  return axis_type_infos;
}

bool OpCutInfoUtils::GetNewOpSliceInfo(const FuncGraphPtr &graph) {
  auto node_list = TopoSort(graph->get_return());
  for (const auto &node : node_list) {
    if (!AnfUtils::IsRealCNodeKernel(node) || IsPrimitiveCNode(node, prim::kPrimReturn)) {
      continue;
    }
    auto axis_type_infos = GetAxisTypeInfo(node->cast<CNodePtr>());
    if (axis_type_infos.empty()) {
      continue;
    }
    auto op_calc_info = std::make_shared<OpCalcInfo>();
    op_calc_info->Initialize();
    op_calc_info->SetL1FusionEnable(OpL1FusionType::L1FUSION_DISABLE);
    op_calc_info->SetMinTbeL1Space(0);
    if (!ConvertAxisTypeInfoToCalcInfo(axis_type_infos, op_calc_info)) {
      MS_LOG(WARNING) << "Node " << node->fullname_with_scope() << " convert axis_type_info to op_calc_info failed.";
      continue;
    }
    common::AnfAlgo::SetNodeAttr(kAttrOpSliceInfo, MakeValue(kernel::OpCalcInfoToJSON(*op_calc_info)), node);
  }
  return true;
}
}  // namespace opt
}  // namespace mindspore
