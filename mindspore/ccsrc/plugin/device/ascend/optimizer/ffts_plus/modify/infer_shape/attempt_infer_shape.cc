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

#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/attempt_infer_shape.h"
#include <vector>
#include <functional>
#include <algorithm>
#include <memory>
#include "include/common/utils/anfalgo.h"
#include "kernel/kernel.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "plugin/device/ascend/kernel/tbe/tbe_kernel_mod.h"
#include "plugin/device/ascend/kernel/tbe/tiling/op_tiling_adapter.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/infer_shape_utils.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/shape_transform.h"

namespace mindspore {
namespace opt {
namespace {
constexpr size_t kMatchMaxTryCount = 30;
constexpr int64_t kNumTwo = 2;
}  // namespace

void AttemptInferShape::CalcInputShapeRange(int64_t input_dim_value, int64_t output_dim_value,
                                            const ShapeRange &orig_shape_range, ShapeRange *shape_range) const {
  int64_t input_orig_value = orig_shape_range.input_range_.second - orig_shape_range.input_range_.first;
  int64_t output_orig_value = orig_shape_range.output_range_.second - orig_shape_range.output_range_.first;
  int64_t input_overlap = input_dim_value - input_orig_value;
  int64_t output_overlap = output_dim_value - output_orig_value;
  input_overlap = input_overlap == 0 ? 1 : input_overlap;
  output_overlap = output_overlap == 0 ? 1 : output_overlap;

  shape_range->input_range_.first =
    (shape_range->output_range_.first - orig_shape_range.output_range_.first) * input_overlap / output_overlap +
    orig_shape_range.output_range_.first;
  shape_range->input_range_.second = shape_range->input_range_.first + input_dim_value;
}

bool AttemptInferShape::UpdateInputShapeSliceInfo(size_t cut_idx,
                                                  const std::map<size_t, std::map<size_t, int64_t>> &input_change,
                                                  const std::vector<ShapeSliceInfo> &output_shape_slices,
                                                  std::vector<ShapeSliceInfo> *input_shape_slices) const {
  if (input_change.empty() || input_change.cbegin()->second.empty()) {
    MS_LOG(WARNING) << "Input change is empty.";
    return false;
  }
  size_t input_axis = input_change.cbegin()->second.cbegin()->first;
  int64_t input_dim_value = input_change.cbegin()->second.cbegin()->second;
  if (output_shape_slices.empty() || output_shape_slices.front().shape_range.empty() ||
      cut_idx >= output_shape_slices.front().shape_range.cbegin()->second.size()) {
    MS_LOG(WARNING) << "Output shape slices has wrong size.";
    return false;
  }
  size_t cut = output_shape_slices.front().shape_range.cbegin()->second.size();
  if (cut == 0) {
    MS_LOG(WARNING) << "Cut is 0.";
    return false;
  }
  size_t input_tensor_idx = input_change.cbegin()->first;
  size_t output_tensor_idx = output_shape_slices.front().tensor_idx;
  size_t output_axis = output_shape_slices.front().shape_range.cbegin()->first;
  auto output_range = output_shape_slices.front().shape_range.cbegin()->second[cut_idx];
  int64_t output_dim_value = output_range.second - output_range.first;

  // get input/output original cut range without overlap
  auto output_orig_shape = AnfAlgo::GetOutputDeviceShape(node_, output_tensor_idx);
  if (output_axis > output_orig_shape.size()) {
    MS_LOG(WARNING) << "Output axis [" << output_axis << "] is out of range " << output_orig_shape.size();
    return false;
  }
  int64_t output_orig_dim = output_orig_shape[output_axis];
  auto input_orig_shape = AnfAlgo::GetInputDeviceShape(node_, input_tensor_idx);
  if (input_axis > input_orig_shape.size()) {
    MS_LOG(WARNING) << "Input axis [" << input_axis << "] is out of range " << input_orig_shape.size();
    return false;
  }
  int64_t input_orig_dim = input_orig_shape[input_axis];
  std::vector<DimRange> output_orig_range;
  std::vector<DimRange> input_orig_range;
  if (!InferShapeUtils::ConvertShape2ShapeRange(output_orig_dim, cut, &output_orig_range)) {
    MS_LOG(WARNING) << "ConvertShape2ShapeRange failed.";
    return false;
  }
  if (!InferShapeUtils::ConvertShape2ShapeRange(input_orig_dim, cut, &input_orig_range)) {
    MS_LOG(WARNING) << "ConvertShape2ShapeRange failed.";
    return false;
  }

  if (cut_idx >= cut) {
    MS_LOG(WARNING) << "Cut idx [" << cut_idx << "] is out of range " << cut;
    return false;
  }
  ShapeRange orig_shape_range(input_orig_range[cut_idx].first, input_orig_range[cut_idx].second,
                              output_orig_range[cut_idx].first, output_orig_range[cut_idx].second);
  ShapeRange shape_range(0, 0, output_range.first, 0);
  CalcInputShapeRange(input_dim_value, output_dim_value, orig_shape_range, &shape_range);
  for (auto &input : *input_shape_slices) {
    input.shape_range[input_axis].push_back(shape_range.input_range_);
  }
  return true;
}

bool AttemptInferShape::CalcOutputDimValueWithRange(const std::vector<ShapeSliceInfo> &output_shape_slices,
                                                    size_t output_axis, size_t cut_idx, int64_t *out_dim_value) const {
  auto iter = output_shape_slices.front().shape_range.find(output_axis);
  if (iter == output_shape_slices.front().shape_range.cend()) {
    return false;
  }
  if (cut_idx >= iter->second.size()) {
    return false;
  }
  *out_dim_value = iter->second[cut_idx].second - iter->second[cut_idx].first;
  return true;
}

bool AttemptInferShape::CalcInputDimValueWithOrigDimValue(int64_t input_orig_dim, int64_t output_orig_dim,
                                                          int64_t out_dim_value, int64_t *in_dim_value) const {
  if (input_orig_dim <= 0 || output_orig_dim <= 0) {
    MS_LOG(WARNING) << "Original input dim value [" << input_orig_dim << "] or output dim value [" << output_orig_dim
                    << "] is wrong, which is less than 0.";
    return false;
  }
  int64_t stride;
  if (output_orig_dim > input_orig_dim) {
    stride = output_orig_dim / input_orig_dim;
    *in_dim_value = out_dim_value / stride;
  } else {
    stride = input_orig_dim / output_orig_dim;
    *in_dim_value = out_dim_value * stride;
  }
  return true;
}

void AttemptInferShape::FillDimValueMap(const std::vector<ShapeSliceInfo> &shape_slices, int64_t dim_value, size_t axis,
                                        std::map<size_t, std::map<size_t, int64_t>> *dim_value_map) const {
  for (const auto &shape_slice : shape_slices) {
    (*dim_value_map)[shape_slice.tensor_idx][axis] = dim_value;
  }
}

bool AttemptInferShape::SetInputOriginShape(size_t input_idx, ::ge::GeTensorDesc *input_tensor) const {
  auto format = AnfAlgo::GetInputFormat(node_, input_idx);
  auto device_shape = input_tensor->GetShape().GetDims();
  auto host_shape = input_tensor->GetOriginShape().GetDims();
  auto shape_transform = ShapeTransform{format, kOpFormat_DEFAULT, device_shape, host_shape};
  if (!TuneShapeTransform::GetInstance().Progress(&shape_transform)) {
    MS_LOG(WARNING) << "Call TuneShapeTransform Progress failed for node " << node_->fullname_with_scope()
                    << ", input index: " << input_idx;
    return false;
  }
  input_tensor->SetOriginShape(::ge::GeShape(shape_transform.dst_shape));
  return true;
}

bool AttemptInferShape::GetOutputDimShape(const ::ge::OpDescPtr &op_desc, ::ge::Operator *ge_op,
                                          std::map<size_t, std::map<size_t, int64_t>> *output_target) const {
  MS_EXCEPTION_IF_NULL(op_desc);
  auto infer_shape_func = ::ge::OperatorFactoryImpl::GetInferShapeFunc(ge_op->GetOpType());
  if (infer_shape_func == nullptr) {
    MS_LOG(INFO) << "Cannot find InferShape function from CANN for op [" << ge_op->GetOpType() << "].";
    return false;
  }
  op_desc->AddInferFunc(infer_shape_func);
  auto ret = op_desc->CallInferFunc(*ge_op);
  if (ret != 0) {
    MS_LOG(INFO) << "Call InferShape function from CANN failed, node: " << node_->fullname_with_scope();
    return false;
  }
  for (auto &output : *output_target) {
    if (output.first > op_desc->GetOutputsSize()) {
      MS_LOG(WARNING) << "Output index [" << output.first << "] is out of range " << op_desc->GetOutputsSize();
      return false;
    }
    auto output_tensor = op_desc->GetOutputDesc(output.first);
    for (auto &axis_value : output.second) {
      if (axis_value.first >= output_tensor.GetShape().GetDims().size()) {
        MS_LOG(WARNING) << "Output " << output.first << " axis [" << axis_value.first << "] is out of range "
                        << output_tensor.GetShape().GetDims().size();
        return false;
      }
      axis_value.second = output_tensor.GetShape().GetDim(axis_value.first);
    }
  }
  return true;
}

bool AttemptInferShape::GetOutputDimShapeFromInputByInferShape(
  const std::map<size_t, std::map<size_t, int64_t>> &input_change,
  std::map<size_t, std::map<size_t, int64_t>> *output_target) const {
  // create ge operator
  ::ge::ComputeGraphPtr ge_graph = std::make_shared<::ge::ComputeGraph>("default");
  device::tiling::OpTilingCalculateAdapter op_converter;
  AnfAlgo::SetKernelMod(std::make_shared<kernel::TbeKernelMod>(std::make_shared<kernel::KernelPack>()), node_.get());
  auto ge_op = op_converter.AnfNodeToGeOperatorAdapter(node_, &ge_graph, std::map<uint32_t, tensor::TensorPtr>{}, "");
  AnfAlgo::SetKernelMod(nullptr, node_.get());
  auto op_desc = ::ge::OpDescUtils::GetOpDescFromOperator(ge_op);

  // set input dim value into op_desc
  for (const auto &input : input_change) {
    if (input.first > op_desc->GetInputsSize()) {
      MS_LOG(WARNING) << "Input index [" << input.first << "] is out of range " << op_desc->GetInputsSize();
      return false;
    }
    auto input_tensor = op_desc->GetInputDesc(input.first);
    for (const auto &axis_value : input.second) {
      if (axis_value.first >= input_tensor.GetShape().GetDims().size()) {
        MS_LOG(WARNING) << "Input " << input.first << " axis [" << axis_value.first << "] is out of range "
                        << input_tensor.GetShape().GetDims().size();
        return false;
      }
      (void)input_tensor.MutableShape().SetDim(axis_value.first, axis_value.second);
    }
    if (!SetInputOriginShape(input.first, &input_tensor)) {
      MS_LOG(WARNING) << "SetInputOriginShape failed.";
      return false;
    }
    op_desc->UpdateInputDesc(input.first, input_tensor);
  }

  // call infer shape
  if (!GetOutputDimShape(op_desc, &ge_op, output_target)) {
    MS_LOG(WARNING) << "GetOutputDimShape failed.";
    return false;
  }

  return true;
}

bool AttemptInferShape::GetInputDimUpperBound(std::map<size_t, std::map<size_t, int64_t>> *input_change,
                                              std::map<size_t, std::map<size_t, int64_t>> *output_target,
                                              int64_t *upper_bound) const {
  if (input_change->empty() || input_change->cbegin()->second.empty() || output_target->empty() ||
      output_target->cbegin()->second.empty()) {
    MS_LOG(WARNING) << "The dim value of input/output is empty.";
    return false;
  }
  size_t input_axis = input_change->cbegin()->second.cbegin()->first;
  int64_t input_dim_value = input_change->cbegin()->second.cbegin()->second;
  size_t output_idx = output_target->cbegin()->first;
  size_t output_axis = output_target->cbegin()->second.cbegin()->first;
  int64_t output_dim_value = output_target->cbegin()->second.cbegin()->second;
  *upper_bound = input_dim_value;
  int64_t persume_output = output_dim_value;
  auto output_shape = AnfAlgo::GetOutputDeviceShape(node_, output_idx);
  if (output_axis >= output_shape.size()) {
    MS_LOG(WARNING) << "Output " << output_idx << " axis [" << output_axis << "] is out of range "
                    << output_shape.size();
    return false;
  }
  int64_t total_output_dim_value = output_shape[output_axis];
  size_t upper_bound_try_count = 0;
  while (persume_output <= total_output_dim_value) {
    *upper_bound = *upper_bound * kNumTwo;
    for (auto &input : *input_change) {
      input.second[input_axis] = *upper_bound;
    }
    for (auto &output : *output_target) {
      output.second[output_axis] = output_dim_value;
    }
    if (!GetOutputDimShapeFromInputByInferShape(*input_change, output_target)) {
      MS_LOG(WARNING) << "Forward infer shape failed with input axis: " << input_axis
                      << ", dim value: " << input_dim_value << ", output axis: " << output_axis;
      return false;
    }
    if (output_target->cbegin()->second.at(output_axis) >= output_dim_value) {
      MS_LOG(DEBUG) << "Binary match found input upper bound " << upper_bound << ", output target " << output_dim_value;
      return true;
    }
    ++upper_bound_try_count;
    if (upper_bound_try_count >= kMatchMaxTryCount) {
      MS_LOG(WARNING) << "Too many attempts, cannot find upper bound.";
      return false;
    }
  }
  MS_LOG(WARNING) << "Failed to find upper bound for input " << input_change->cbegin()->first << " axis " << input_axis;
  return false;
}

bool AttemptInferShape::GetInputDimLowerBound(std::map<size_t, std::map<size_t, int64_t>> *input_change,
                                              std::map<size_t, std::map<size_t, int64_t>> *output_target,
                                              int64_t *lower_bound) const {
  if (input_change->size() != 1 || output_target->size() != 1 || input_change->cbegin()->second.empty() ||
      output_target->cbegin()->second.empty()) {
    MS_LOG(WARNING) << "Cut dim for binary matching is not 1.";
    return false;
  }
  size_t input_axis = input_change->cbegin()->second.cbegin()->first;
  int64_t input_dim_value = input_change->cbegin()->second.cbegin()->second;
  size_t output_axis = output_target->cbegin()->second.cbegin()->first;
  int64_t output_dim_value = output_target->cbegin()->second.cbegin()->second;
  *lower_bound = input_dim_value;
  int64_t persume_output = output_dim_value;
  size_t lower_bound_try_count = 0;
  while (persume_output > 1) {
    *lower_bound = *lower_bound / kNumTwo;
    for (auto &input : *input_change) {
      input.second[input_axis] = *lower_bound;
    }
    for (auto &output : *output_target) {
      output.second[output_axis] = output_dim_value;
    }
    if (!GetOutputDimShapeFromInputByInferShape(*input_change, output_target)) {
      MS_LOG(WARNING) << "Forward infer shape failed with input axis: " << input_axis
                      << ", dim value: " << input_dim_value << ", output axis: " << output_axis;
      return false;
    }
    if (output_target->cbegin()->second.at(output_axis) <= output_dim_value) {
      MS_LOG(DEBUG) << "Binary match found input lower bound " << lower_bound << ", output target " << output_dim_value;
      return true;
    }
    ++lower_bound_try_count;
    if (lower_bound_try_count >= kMatchMaxTryCount) {
      MS_LOG(WARNING) << "Too many attempts, cannot find lower bound.";
      return false;
    }
  }
  MS_LOG(WARNING) << "Failed to find lower bound for input " << input_change->cbegin()->first << " axis " << input_axis;
  return false;
}

bool AttemptInferShape::MatchInputDimValueBetweenBounds(
  int64_t lower_bound, int64_t upper_bound, std::map<size_t, std::map<size_t, int64_t>> *input_change,
  std::map<size_t, std::map<size_t, int64_t>> *output_target) const {
  if (input_change->size() != 1 || output_target->size() != 1 || input_change->cbegin()->second.empty() ||
      output_target->cbegin()->second.empty()) {
    MS_LOG(WARNING) << "The dim value of input/output is empty.";
    return false;
  }
  size_t input_axis = input_change->cbegin()->second.cbegin()->first;
  size_t output_axis = output_target->cbegin()->second.cbegin()->first;
  int64_t output_dim_value = output_target->cbegin()->second.cbegin()->second;
  if (upper_bound <= lower_bound) {
    MS_LOG(WARNING) << "Lower bound " << lower_bound << " is not less than upper bound " << upper_bound;
    return false;
  }

  for (int64_t input_value = lower_bound + 1; input_value < upper_bound; ++input_value) {
    for (auto &input : *input_change) {
      input.second[input_axis] = input_value;
    }
    for (auto &output : *output_target) {
      output.second[output_axis] = output_dim_value;
    }
    if (!GetOutputDimShapeFromInputByInferShape(*input_change, output_target)) {
      MS_LOG(WARNING) << "Forward infer shape failed with input axis: " << input_axis
                      << ", output axis: " << output_axis;
      return false;
    }
    if (output_target->cbegin()->second.at(output_axis) == output_dim_value) {
      MS_LOG(DEBUG) << "Binary match input " << input_change->cbegin()->first << ", axis " << input_axis << " succeed.";
      return true;
    }
    if (output_target->cbegin()->second.at(output_axis) > output_dim_value) {
      MS_LOG(WARNING)
        << "Binary match found an output larger than output target, but cannot find exactly the same one.";
      return false;
    }
  }
  MS_LOG(WARNING) << "After traverse all value between lower and upper bound, cannot find an right input dim value.";
  return false;
}

bool AttemptInferShape::SingleCutMatchInputAndOutput(size_t cut_idx, const CutPlan &cut_plan,
                                                     const std::vector<ShapeSliceInfo> &output_shape_slices,
                                                     std::vector<ShapeSliceInfo> *input_shape_slices) const {
  size_t input_axis = LongToSize(cut_plan.in_tensor_cuts.front().axes.front());
  size_t output_axis = LongToSize(cut_plan.out_tensor_cuts.front().axes.front());
  auto input_orig_shape = AnfAlgo::GetInputDeviceShape(node_, input_shape_slices->front().tensor_idx);
  if (input_axis > input_orig_shape.size()) {
    MS_LOG(WARNING) << "Input axis [" << input_axis << "] is out of range " << input_orig_shape.size();
    return false;
  }
  int64_t input_orig_dim = input_orig_shape[input_axis];
  auto output_orig_shape = AnfAlgo::GetOutputDeviceShape(node_, output_shape_slices.front().tensor_idx);
  if (output_axis > output_orig_shape.size()) {
    MS_LOG(WARNING) << "Output axis [" << output_axis << "] is out of range " << output_orig_shape.size();
    return false;
  }
  int64_t output_orig_dim = output_orig_shape[output_axis];

  // get input/output dim value of cut_idx of axis
  int64_t in_dim_value;
  int64_t out_dim_value;
  if (!CalcOutputDimValueWithRange(output_shape_slices, output_axis, cut_idx, &out_dim_value)) {
    MS_LOG(WARNING) << "CalcOutputDimValueWithRange failed.";
    return false;
  }
  if (!CalcInputDimValueWithOrigDimValue(input_orig_dim, output_orig_dim, out_dim_value, &in_dim_value)) {
    MS_LOG(WARNING) << "CalcInputDimValueWithOrigDimValue failed.";
    return false;
  }

  // tensor_idx, axis, dim_value
  std::map<size_t, std::map<size_t, int64_t>> input_change;
  std::map<size_t, std::map<size_t, int64_t>> output_target;
  FillDimValueMap(*input_shape_slices, in_dim_value, input_axis, &input_change);
  FillDimValueMap(output_shape_slices, out_dim_value, output_axis, &output_target);
  if (!GetOutputDimShapeFromInputByInferShape(input_change, &output_target)) {
    MS_LOG(WARNING) << "Forward infer shape failed with input axis: " << input_axis << ", dim value: " << in_dim_value
                    << ", output axis: " << output_axis;
    return false;
  }
  // if forward infer shape result is not equal to output dim value, try binary match
  if (output_target[output_shape_slices.front().tensor_idx][output_axis] != out_dim_value) {
    FillDimValueMap(*input_shape_slices, in_dim_value, input_axis, &input_change);
    FillDimValueMap(output_shape_slices, out_dim_value, output_axis, &output_target);
    int64_t lower_bound = -1;
    int64_t upper_bound = -1;
    if (output_target[output_shape_slices.front().tensor_idx][output_axis] < out_dim_value) {
      lower_bound = in_dim_value;
      if (!GetInputDimUpperBound(&input_change, &output_target, &upper_bound)) {
        MS_LOG(WARNING) << "GetInputDimUpperBound failed.";
        return false;
      }
    } else {
      upper_bound = in_dim_value;
      if (!GetInputDimLowerBound(&input_change, &output_target, &lower_bound)) {
        MS_LOG(WARNING) << "GetInputDimLowerBound failed.";
        return false;
      }
    }
    FillDimValueMap(*input_shape_slices, in_dim_value, input_axis, &input_change);
    FillDimValueMap(output_shape_slices, out_dim_value, output_axis, &output_target);
    if (!MatchInputDimValueBetweenBounds(lower_bound, upper_bound, &input_change, &output_target)) {
      MS_LOG(WARNING) << "MatchInputDimValueBetweenBounds failed.";
      return false;
    }
  }
  if (!UpdateInputShapeSliceInfo(cut_idx, input_change, output_shape_slices, input_shape_slices)) {
    MS_LOG(WARNING) << "UpdateInputShapeSliceInfo failed.";
    return false;
  }
  return true;
}

bool AttemptInferShape::FullFillInputSliceInfo(const CutPlan &cut_plan,
                                               std::vector<ShapeSliceInfo> *input_shape_slices) const {
  for (size_t cut_input_idx = 0; cut_input_idx < cut_plan.in_tensor_cuts.size(); ++cut_input_idx) {
    ShapeSliceInfo input_slice;
    input_slice.tensor_idx = IntToSize(cut_plan.in_tensor_cuts[cut_input_idx].tensor_idx);
    std::vector<int64_t> input_axes = cut_plan.in_tensor_cuts[cut_input_idx].axes;
    // TODO(hs): only support one axis cut in one cutplan now
    if (input_axes.size() != 1) {
      MS_LOG(WARNING) << "Can only cut one axis in one cut plan, but got " << input_axes.size() << " axis.";
      return false;
    }
    for (auto axis : input_axes) {
      input_slice.shape_range[axis] = {};
    }
    input_shape_slices->push_back(input_slice);
  }
  return true;
}

bool AttemptInferShape::FullFillOutputSliceInfo(size_t cut, std::vector<ShapeSliceInfo> *output_shape_slices) const {
  for (size_t output_slice_idx = 0; output_slice_idx < output_shape_slices->size(); ++output_slice_idx) {
    auto &output_dim_ranges = output_shape_slices->at(output_slice_idx).shape_range;
    // TODO(hs): only support one axis cut in one cutplan now
    if (output_dim_ranges.size() != 1) {
      MS_LOG(WARNING) << "Can only cut one axis in one cut plan, but got " << output_dim_ranges.size() << " axis.";
      return false;
    }
    size_t output_idx = output_shape_slices->at(output_slice_idx).tensor_idx;
    auto output_shape = AnfAlgo::GetOutputDeviceShape(node_, output_idx);
    for (auto &[axis, range_vec] : output_dim_ranges) {
      if (axis >= output_shape.size()) {
        MS_LOG(WARNING) << "Axis is out of range, got shape size [" << output_shape.size() << "] and axis [" << axis
                        << "].";
        return false;
      }
      if (range_vec.empty()) {
        if (!InferShapeUtils::ConvertShape2ShapeRange(output_shape[axis], cut, &range_vec)) {
          MS_LOG(WARNING) << "ConvertShape2ShapeRange failed.";
          return false;
        }
      }
    }
  }
  return true;
}

bool AttemptInferShape::CheckOneToOneMapping(const std::vector<ShapeSliceInfo> &input_shape_slices,
                                             const std::vector<ShapeSliceInfo> &output_shape_slices) const {
  // check input
  if (input_shape_slices.empty() || input_shape_slices.front().shape_range.empty()) {
    MS_LOG(WARNING) << "The shape range size of input_shape_slice is empty.";
    return false;
  }
  size_t input_cut_axis = input_shape_slices.front().shape_range.cbegin()->first;
  for (const auto &input_slice : input_shape_slices) {
    if (input_slice.shape_range.size() != 1) {
      MS_LOG(WARNING) << "Input " << input_slice.tensor_idx << " has multi cut axis, not supported yet.";
      return false;
    }
    if (input_slice.shape_range.cbegin()->first != input_cut_axis) {
      MS_LOG(WARNING) << "Input " << input_slice.tensor_idx << " cut axis not same, expacted " << input_cut_axis
                      << ", but got " << input_slice.shape_range.cbegin()->first;
      return false;
    }
  }

  // check output
  if (output_shape_slices.empty() || output_shape_slices.front().shape_range.empty()) {
    MS_LOG(WARNING) << "The shape range size of output_shape_slice is empty.";
    return false;
  }
  size_t output_cut_axis = output_shape_slices.front().shape_range.cbegin()->first;
  for (const auto &output_slice : output_shape_slices) {
    if (output_slice.shape_range.size() != 1) {
      MS_LOG(WARNING) << "Output " << output_slice.tensor_idx << " has multi cut axis, not supported yet.";
      return false;
    }
    if (output_slice.shape_range.cbegin()->first != output_cut_axis) {
      MS_LOG(WARNING) << "Output " << output_slice.tensor_idx << " cut axis not same, expacted " << output_cut_axis
                      << ", but got " << output_slice.shape_range.cbegin()->first;
      return false;
    }
  }

  return true;
}

bool AttemptInferShape::UpdateOutputShapeSliceInfo(size_t cut, const std::vector<ShapeSliceInfo> &output_shape_slices,
                                                   std::map<size_t, std::vector<DimRange>> *output_dim_ranges) const {
  size_t output_idx = output_shape_slices.front().tensor_idx;
  auto output_shape = AnfAlgo::GetOutputDeviceShape(node_, output_idx);
  for (auto &[axis, range_vec] : *output_dim_ranges) {
    if (axis >= output_shape.size()) {
      MS_LOG(WARNING) << "Axis is out of range, got shape size [" << output_shape.size() << "] and axis [" << axis
                      << "].";
      return false;
    }
    if (range_vec.empty()) {
      if (!InferShapeUtils::ConvertShape2ShapeRange(output_shape[axis], cut, &range_vec)) {
        MS_LOG(WARNING) << "ConvertShape2ShapeRange failed.";
        return false;
      }
    }
  }
  return true;
}

bool AttemptInferShape::UpdateShapeSliceInfoByForwardInfer(size_t cut, const CutPlan &cut_plan,
                                                           std::vector<ShapeSliceInfo> *output_shape_slices,
                                                           std::vector<ShapeSliceInfo> *input_shape_slices) const {
  MS_EXCEPTION_IF_NULL(node_);
  MS_EXCEPTION_IF_NULL(output_shape_slices);
  MS_EXCEPTION_IF_NULL(input_shape_slices);
  if (!FullFillInputSliceInfo(cut_plan, input_shape_slices)) {
    MS_LOG(WARNING) << "Node " << node_->fullname_with_scope() << " FullFillInputSliceInfo failed.";
    return false;
  }
  if (!FullFillOutputSliceInfo(cut, output_shape_slices)) {
    MS_LOG(WARNING) << "Node " << node_->fullname_with_scope() << " FullFillOutputSliceInfo failed.";
    return false;
  }
  // all inputs or outputs must cut only one same axis
  if (!CheckOneToOneMapping(*input_shape_slices, *output_shape_slices)) {
    MS_LOG(WARNING) << "AttemptInferShape only support one axis to one axis, can't support attempted shape.";
    return false;
  }
  if (cut_plan.in_tensor_cuts.empty() || cut_plan.in_tensor_cuts.front().axes.empty() ||
      cut_plan.out_tensor_cuts.empty() || cut_plan.out_tensor_cuts.front().axes.empty()) {
    MS_LOG(WARNING) << "Input/output cut axis is empty in cutplan.";
    return false;
  }
  int64_t input_axis = LongToSize(cut_plan.in_tensor_cuts.front().axes.front());
  int64_t output_axis = LongToSize(cut_plan.out_tensor_cuts.front().axes.front());

  std::map<int64_t, int64_t> out_to_in_cache;
  for (size_t cut_idx = 0; cut_idx < cut; ++cut_idx) {
    auto output_dim_ranges = output_shape_slices->front().shape_range;
    // TODO(ycj): size check and UpdateOutputShapeSliceInfo is already done in FullFillOutputSliceInfo
    if (output_dim_ranges.size() != 1) {
      MS_LOG(WARNING) << "Can only cut one axis in one cut plan, but got " << output_dim_ranges.size() << " axis.";
      return false;
    }
    if (!UpdateOutputShapeSliceInfo(cut, *output_shape_slices, &output_dim_ranges)) {
      MS_LOG(WARNING) << "UpdateOutputShapeSliceInfo failed.";
      return false;
    }
    // if this output value is inferred before, using cached input result
    auto out_range = output_dim_ranges.cbegin()->second[cut_idx];
    int64_t inferred_out = out_range.second - out_range.first;
    if (out_to_in_cache.find(inferred_out) != out_to_in_cache.cend()) {
      std::map<size_t, std::map<size_t, int64_t>> input_change;
      for (const auto &input : *input_shape_slices) {
        input_change[input.tensor_idx][input_axis] = out_to_in_cache[inferred_out];
      }
      std::map<size_t, std::map<size_t, int64_t>> output_target;
      for (const auto &output : *output_shape_slices) {
        output_target[output.tensor_idx][output_axis] = inferred_out;
      }
      if (!UpdateInputShapeSliceInfo(cut_idx, input_change, *output_shape_slices, input_shape_slices)) {
        MS_LOG(WARNING) << "UpdateInputShapeSliceInfo failed.";
        return false;
      }
      continue;
    }
    // call match function with forward infer
    if (!SingleCutMatchInputAndOutput(cut_idx, cut_plan, *output_shape_slices, input_shape_slices)) {
      MS_LOG(WARNING) << "Node " << node_->fullname_with_scope()
                      << " cannot match input and output, attempt infer shape failed.";
      return false;
    }
    // cache infer result
    if (input_shape_slices->empty() || input_shape_slices->front().shape_range.empty() ||
        cut_idx >= input_shape_slices->front().shape_range.cbegin()->second.size()) {
      MS_LOG(WARNING) << "Inferred input shape slice has wrong size.";
      return false;
    }
    auto in_range = input_shape_slices->front().shape_range.cbegin()->second[cut_idx];
    int64_t inferred_in = in_range.second - in_range.first;
    out_to_in_cache[inferred_out] = inferred_in;
  }
  return true;
}
}  // namespace opt
}  // namespace mindspore
