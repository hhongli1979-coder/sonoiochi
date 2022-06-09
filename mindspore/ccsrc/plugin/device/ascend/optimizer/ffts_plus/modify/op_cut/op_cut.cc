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

#include "plugin/device/ascend/optimizer/ffts_plus/modify/op_cut/op_cut.h"
#include <vector>
#include <algorithm>
#include "utils/convert_utils_base.h"
#include "include/common/utils/anfalgo.h"
#include "backend/common/session/anf_runtime_algorithm.h"

namespace mindspore {
namespace opt {
namespace {
constexpr size_t kAxisMaxCut = 50;
}  // namespace

NodeCalcInfo::NodeCalcInfo(const CNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  node_name_ = node->fullname_with_scope();
  size_t input_num = common::AnfAlgo::GetInputTensorNum(node);
  for (size_t i = 0; i < input_num; ++i) {
    auto input_shape = AnfAlgo::GetInputDeviceShape(node, i);
    std::vector<int64_t> int_shape;
    std::transform(input_shape.begin(), input_shape.end(), std::back_inserter(int_shape), SizeToLong);
    in_tensor_shapes_.push_back(int_shape);
  }
  size_t output_num = common::AnfAlgo::GetOutputTensorNum(node);
  for (size_t i = 0; i < output_num; ++i) {
    auto output_shape = AnfAlgo::GetOutputDeviceShape(node, i);
    std::vector<int64_t> int_shape;
    std::transform(output_shape.begin(), output_shape.end(), std::back_inserter(int_shape), SizeToLong);
    out_tensor_shapes_.push_back(int_shape);
  }
}

bool NodeCalcInfo::GetInputTensorShapeDim(size_t tensor_idx, size_t axis, int64_t *dim_value) const {
  if (tensor_idx >= in_tensor_shapes_.size()) {
    return false;
  }
  auto tensor_shape = in_tensor_shapes_[tensor_idx];
  if (axis >= tensor_shape.size()) {
    return false;
  }
  *dim_value = tensor_shape[axis];
  return true;
}

bool NodeCalcInfo::GetOutputTensorShapeDim(size_t tensor_idx, size_t axis, int64_t *dim_value) const {
  if (tensor_idx >= out_tensor_shapes_.size()) {
    return false;
  }
  auto tensor_shape = out_tensor_shapes_[tensor_idx];
  if (axis >= tensor_shape.size()) {
    return false;
  }
  *dim_value = tensor_shape[axis];
  return true;
}

size_t NodeCalcInfo::GetMaxCutNumOfCutPlan(size_t cut_plan_idx) const {
  if (cut_plan_idx >= cut_plans_.size()) {
    return 1;
  }
  std::vector<int64_t> cut_num_vec;  // record cut num for inputs/outputs
  const auto &cut_plan = cut_plans_[cut_plan_idx];
  // get cut num for input tensors
  for (auto &tensor_cut : cut_plan.in_tensor_cuts) {
    int64_t cut_num = 1;
    for (auto axis : tensor_cut.axes) {
      int64_t dim_value;
      if (!GetInputTensorShapeDim(IntToSize(tensor_cut.tensor_idx), LongToSize(axis), &dim_value)) {
        MS_LOG(INFO) << "Get input shape dim value failed.";
        return 1;
      }
      cut_num *= dim_value;
    }
    cut_num_vec.push_back(cut_num);
  }
  // get cut num for output tensors, not need by reduce
  if (!cut_plan.is_reduce) {
    for (auto &tensor_cut : cut_plan.out_tensor_cuts) {
      int64_t cut_num = 1;
      for (auto axis : tensor_cut.axes) {
        int64_t dim_value;
        if (!GetOutputTensorShapeDim(IntToSize(tensor_cut.tensor_idx), LongToSize(axis), &dim_value)) {
          MS_LOG(INFO) << "Get output shape dim value failed.";
          return 1;
        }
        cut_num *= dim_value;
      }
      cut_num_vec.push_back(cut_num);
    }
  }

  if (cut_num_vec.empty()) {
    MS_LOG(INFO) << "No valid cut num for this cut plan, just make 1 cut.";
    return 1;
  }
  auto min_cut = std::min_element(cut_num_vec.begin(), cut_num_vec.end());
  if (*min_cut <= 0) {
    MS_LOG(INFO) << "Get min cut < 0, invalid cut or dynamic shape, just make 1 cut.";
    return 1;
  }
  return LongToSize(*min_cut);
}

size_t NodeCalcInfo::GetMaxCutNumOfNode() const {
  size_t total_cut_num = 1;
  for (size_t i = 0; i < cut_plans_.size(); ++i) {
    size_t cur_cut_num = GetMaxCutNumOfCutPlan(i);
    if (cur_cut_num > kAxisMaxCut) {
      MS_LOG(INFO) << "Node [" << node_name_ << "]'s " << i << "th cut plan origin cut " << cur_cut_num
                   << " is larger than " << kAxisMaxCut << ", just lower to " << kAxisMaxCut;
      cur_cut_num = kAxisMaxCut;
    }
    total_cut_num *= cur_cut_num;
  }
  return total_cut_num;
}

size_t NodeCalcInfo::GetMaxCutNumOfNAxis() const {
  size_t cut_num = 1;
  for (size_t i = 0; i < cut_plans_.size(); ++i) {
    if (IsHighestAxis(i)) {
      cut_num = GetMaxCutNumOfCutPlan(i);
      break;
    }
  }
  return cut_num;
}

bool NodeCalcInfo::IsHighestAxis(size_t cut_plan_idx) const {
  if (cut_plan_idx >= cut_plans_.size()) {
    return false;
  }
  return IsHighestAxis(cut_plans_[cut_plan_idx]);
}

bool NodeCalcInfo::IsHighestAxis(const CutPlan &cut_plan) const {
  // check input tensors
  if (std::any_of(cut_plan.in_tensor_cuts.begin(), cut_plan.in_tensor_cuts.end(), [](const TensorCut &tensor_cut) {
        return std::any_of(tensor_cut.axes.begin(), tensor_cut.axes.end(), [](int64_t axis) { return axis > 0; });
      })) {
    return false;
  }
  // check output, no need for reduce
  if (!cut_plan.is_reduce) {
    if (std::any_of(cut_plan.out_tensor_cuts.begin(), cut_plan.out_tensor_cuts.end(), [](const TensorCut &tensor_cut) {
          return std::any_of(tensor_cut.axes.begin(), tensor_cut.axes.end(), [](int64_t axis) { return axis > 0; });
        })) {
      return false;
    }
  }
  return true;
}

bool NodeCalcInfo::IsValidInputTensorCut(const TensorCut &tensor_cut) const {
  if (tensor_cut.tensor_idx < 0) {
    MS_LOG(INFO) << "Invalid tensor index: " << tensor_cut.tensor_idx;
    return false;
  }
  for (auto axis : tensor_cut.axes) {
    int64_t dim_value = 0;
    if (!GetInputTensorShapeDim(IntToSize(tensor_cut.tensor_idx), LongToSize(axis), &dim_value)) {
      MS_LOG(INFO) << "Get input shape dim value failed.";
      return false;
    }
    if (dim_value == 0) {
      return false;
    }
  }
  return true;
}

bool NodeCalcInfo::IsValidOutputTensorCut(const TensorCut &tensor_cut) const {
  if (tensor_cut.tensor_idx < 0) {
    MS_LOG(INFO) << "Invalid tensor index: " << tensor_cut.tensor_idx;
    return false;
  }
  for (auto axis : tensor_cut.axes) {
    int64_t dim_value = 0;
    if (!GetOutputTensorShapeDim(IntToSize(tensor_cut.tensor_idx), LongToSize(axis), &dim_value)) {
      MS_LOG(INFO) << "Get output shape dim value failed.";
      return false;
    }
    if (dim_value == 0) {
      return false;
    }
  }
  return true;
}

bool NodeCalcInfo::IsValidCutPlan(const CutPlan &cut_plan) const {
  if (cut_plan.is_reduce) {
    for (const auto &tensor_cut : cut_plan.in_tensor_cuts) {
      if (!IsValidInputTensorCut(tensor_cut)) {
        return false;
      }
    }
    for (const auto &tensor_cut : cut_plan.out_tensor_cuts) {
      if (tensor_cut.tensor_idx < 0) {
        MS_LOG(INFO) << "Invalid tensor index: " << tensor_cut.tensor_idx;
        return false;
      }
      if (tensor_cut.axes.empty()) {
        MS_LOG(INFO) << "Invalid empty tensor cut axis.";
        return false;
      }
    }
  } else {
    for (const auto &tensor_cut : cut_plan.in_tensor_cuts) {
      if (!IsValidInputTensorCut(tensor_cut)) {
        return false;
      }
    }
    for (const auto &tensor_cut : cut_plan.out_tensor_cuts) {
      if (!IsValidOutputTensorCut(tensor_cut)) {
        return false;
      }
    }
  }
  return true;
}

bool NodeCalcInfo::GetCutPlan(size_t cut_plan_idx, CutPlan *cut_plan) const {
  if (cut_plan_idx >= cut_plans_.size()) {
    return false;
  }
  *cut_plan = cut_plans_[cut_plan_idx];
  return true;
}

void NodeCalcInfo::AddCutPlan(const CutPlan &cut_plan) {
  if (!IsValidCutPlan(cut_plan)) {
    MS_LOG(INFO) << "Invalid cut plan, pass it.";
  }
  cut_plans_.push_back(cut_plan);
}

bool FillSplitInputCutInfo(TensorCut *input_tensor_cut, const kernel::InputSplitInfo &input_split_info) {
  input_tensor_cut->tensor_idx = SizeToInt(input_split_info.GetIndex());
  int64_t head_overlap = -1;
  int64_t tail_overlap = -1;
  if (!input_split_info.GetHeadOverLap().empty() && !input_split_info.GetTailOverLap().empty()) {
    head_overlap = input_split_info.GetHeadOverLap()[0];
    tail_overlap = input_split_info.GetTailOverLap()[0];
  }
  // current can only get single op overlap info, later will update overlap info of struct in strategy
  if (head_overlap == -1 && tail_overlap == -1) {
    input_tensor_cut->overlap_flag = OverlapFlag::kNoOverlap;
  } else {
    input_tensor_cut->overlap_flag = OverlapFlag::kOverlap;
  }
  if (input_split_info.GetAxis().empty()) {
    MS_LOG(ERROR) << "No axis! Parse op cut failed!";
    return false;
  }
  input_tensor_cut->axes = input_split_info.GetAxis();
  return true;
}

bool FillReduceOutputCutInfo(TensorCut *output_tensor_cut, const kernel::OutputReduceInfo &output_reduce_info) {
  output_tensor_cut->tensor_idx = SizeToInt(output_reduce_info.GetIndex());
  output_tensor_cut->is_atomic = output_reduce_info.GetIsAtomic();
  output_tensor_cut->reduce_type = output_reduce_info.GetReduceType();
  return true;
}

bool ParseSplitOpCutInfo(const kernel::OpCalcInfo &op_calc_info, size_t cut_index, int32_t cut_id, CutPlan *cut_plan) {
  if (op_calc_info.GetAxisSplitMapVec().size() <= cut_index) {
    MS_LOG(ERROR) << "Op cut_index out of range, axis_split_map size is " << op_calc_info.GetAxisSplitMapVec().size()
                  << ", but got cut_index " << cut_index;
    return false;
  }
  auto axis_split_map = op_calc_info.GetAxisSplitMapVec()[cut_index];
  // set split input cut info
  auto input_split_list = axis_split_map.GetInputSplitInfoVec();
  if (input_split_list.size() > 1) {
    for (size_t tensor_idx = 0; tensor_idx < input_split_list.size(); ++tensor_idx) {
      if (input_split_list[tensor_idx].GetAxis().empty()) {
        MS_LOG(ERROR) << "No axis! Parse op cut failed!";
        return false;
      }
    }
  }
  for (size_t tensor_idx = 0; tensor_idx < input_split_list.size(); ++tensor_idx) {
    TensorCut input_tensor_cut;
    if (!FillSplitInputCutInfo(&input_tensor_cut, input_split_list[tensor_idx])) {
      MS_LOG(ERROR) << "Fill input tensor cut info failed!";
      return false;
    }
    cut_plan->in_tensor_cuts.push_back(input_tensor_cut);
  }
  // set split output cut info
  auto output_split_list = axis_split_map.GetOutputSplitInfoVec();
  for (size_t tensor_idx = 0; tensor_idx < output_split_list.size(); ++tensor_idx) {
    TensorCut output_tensor_cut;
    output_tensor_cut.tensor_idx = output_split_list[tensor_idx].GetIndex();
    if (output_split_list[tensor_idx].GetAxis().empty()) {
      MS_LOG(ERROR) << "No axis! Parse op cut failed!";
      return false;
    }
    output_tensor_cut.axes = output_split_list[tensor_idx].GetAxis();
    cut_plan->out_tensor_cuts.push_back(output_tensor_cut);
  }

  cut_plan->cut_id = cut_id;
  cut_plan->is_reduce = false;
  return true;
}

bool ParseReduceOpCutInfo(const kernel::OpCalcInfo &op_calc_info, size_t cut_index, int32_t cut_id, CutPlan *cut_plan) {
  if (op_calc_info.GetAxisReduceMapVec().size() <= cut_index) {
    MS_LOG(ERROR) << "Op cut_index out of range, axis_reduce_map size is " << op_calc_info.GetAxisReduceMapVec().size()
                  << ", but got cut_index " << cut_index;
    return false;
  }
  auto axis_reduce_map = op_calc_info.GetAxisReduceMapVec()[cut_index];
  // set reduce input cut info
  auto input_reduce_list = axis_reduce_map.GetInputReduceInfoVec();
  if (input_reduce_list.size() > 1) {
    for (size_t tensor_idx = 0; tensor_idx < input_reduce_list.size(); ++tensor_idx) {
      if (input_reduce_list[tensor_idx].GetAxis().empty()) {
        MS_LOG(ERROR) << "No axis! Parse op cut failed!";
        return false;
      }
    }
  }
  for (size_t tensor_idx = 0; tensor_idx < input_reduce_list.size(); ++tensor_idx) {
    TensorCut input_tensor_cut;
    input_tensor_cut.tensor_idx = input_reduce_list[tensor_idx].GetIndex();
    input_tensor_cut.axes = input_reduce_list[tensor_idx].GetAxis();
    cut_plan->in_tensor_cuts.push_back(input_tensor_cut);
  }
  // set reduce output cut info
  auto output_reduce_list = axis_reduce_map.GetOutputReduceInfoVec();
  for (size_t tensor_idx = 0; tensor_idx < output_reduce_list.size(); ++tensor_idx) {
    TensorCut output_tensor_cut;
    (void)FillReduceOutputCutInfo(&output_tensor_cut, output_reduce_list[tensor_idx]);
    cut_plan->in_tensor_cuts.push_back(output_tensor_cut);
  }

  cut_plan->cut_id = cut_id;
  cut_plan->is_reduce = true;
  return true;
}

bool ParseOpCutInfo(const kernel::OpCalcInfo &op_calc_info, const std::vector<OpCut> &op_cuts,
                    const NodeCalcInfoPtr &node_calc_info) {
  for (const auto &op_cut : op_cuts) {
    if (op_cut.split_cut_index >= 0) {
      CutPlan split_cut_plan;
      if (!ParseSplitOpCutInfo(op_calc_info, IntToSize(op_cut.split_cut_index), op_cut.cut_id, &split_cut_plan)) {
        MS_LOG(ERROR) << "ParseSplitOpCutInfo failed with cut_index " << op_cut.split_cut_index << " and cut_id "
                      << op_cut.cut_id;
        return false;
      }
      node_calc_info->AddCutPlan(split_cut_plan);
    }
    if (op_cut.reduce_cut_index >= 0) {
      CutPlan reduce_cut_plan;
      if (!ParseReduceOpCutInfo(op_calc_info, IntToSize(op_cut.reduce_cut_index), op_cut.cut_id, &reduce_cut_plan)) {
        MS_LOG(ERROR) << "ParseReduceOpCutInfo failed with cut_index " << op_cut.reduce_cut_index << " and cut_id "
                      << op_cut.cut_id;
        return false;
      }
      node_calc_info->AddCutPlan(reduce_cut_plan);
    }
  }
  return true;
}
}  // namespace opt
}  // namespace mindspore
