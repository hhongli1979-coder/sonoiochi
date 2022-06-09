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

#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/infer_shape.h"
#include <vector>
#include <functional>
#include <algorithm>
#include <memory>
#include "utils/anf_utils.h"
#include "include/common/utils/anfalgo.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/infer_shape_utils.h"

namespace mindspore {
namespace opt {
namespace {
bool GetUsedAxisTypeInfoStub() { return false; }

bool GetUsedTensorSliceIdx(const std::vector<ShapeSliceInfo> &input_shape_slices, int32_t tensor_idx,
                           size_t *input_slice_vec_idx) {
  for (size_t i = 0; i < input_shape_slices.size(); ++i) {
    if (input_shape_slices[i].tensor_idx == IntToSize(tensor_idx)) {
      *input_slice_vec_idx = i;
      return true;
    }
  }
  return false;
}
}  // namespace

void UsedCutPlan::AddCutPlanAndCut(const CutPlan &cut_plan, size_t cut) {
  cut_plans_.push_back(cut_plan);
  cuts_.push_back(cut);
}

size_t UsedCutPlan::GetNewCutNum() const {
  return std::accumulate(cuts_.begin(), cuts_.end(), 1, std::multiplies<size_t>());
}

size_t UsedCutPlan::GetCutPlanNum() const { return cut_plans_.size(); }

CutPlan UsedCutPlan::GetCutPlan(size_t cut_plan_idx) const {
  if (cut_plan_idx >= cut_plans_.size()) {
    return {};
  }
  return cut_plans_[cut_plan_idx];
}

size_t UsedCutPlan::GetCutNum(size_t cut_plan_idx) const {
  if (cut_plan_idx >= cuts_.size()) {
    return 0;
  }
  return cuts_[cut_plan_idx];
}

int32_t UsedCutPlan::GetCutId(size_t cut_plan_idx) const { return GetCutPlan(cut_plan_idx).cut_id; }

std::vector<int32_t> UsedCutPlan::GetAllInputTensorIdx() const {
  std::vector<int32_t> res;
  for (const auto &cut_plan : cut_plans_) {
    for (const auto &tensor_cut : cut_plan.in_tensor_cuts) {
      if (std::count(res.begin(), res.end(), tensor_cut.tensor_idx) == 0) {
        res.push_back(tensor_cut.tensor_idx);
      }
    }
  }
  return res;
}

std::vector<int32_t> UsedCutPlan::GetAllOutputTensorIdx() const {
  std::vector<int32_t> res;
  for (const auto &cut_plan : cut_plans_) {
    for (const auto &tensor_cut : cut_plan.out_tensor_cuts) {
      if (std::count(res.begin(), res.end(), tensor_cut.tensor_idx) == 0) {
        res.push_back(tensor_cut.tensor_idx);
      }
    }
  }
  return res;
}

InferNodeShape::InferNodeShape(const CNodePtr &node, const NodeCalcInfoPtr &node_calc_info) {
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(node_calc_info);
  node_ = node;
  node_calc_info_ = node_calc_info;
  node_slice_info_ = std::make_shared<NodeSliceInfo>();
}

std::vector<ShapeSliceInfo> InferNodeShape::InferNodeInputShapeStub(const CNodePtr &node, size_t axis,
                                                                    size_t cut_value) {
  auto input_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(node, 0);
  ShapeSliceInfo input_shape_slice;
  GetShapeSlice(input_shape, axis, cut_value, &input_shape_slice);
  return std::vector<ShapeSliceInfo>{input_shape_slice};
}

std::vector<ShapeSliceInfo> InferNodeShape::InferNodeOutputShapeStub(const CNodePtr &node, size_t axis,
                                                                     size_t cut_value) {
  auto output_shape = common::AnfAlgo::GetOutputInferShape(node, 0);
  ShapeSliceInfo output_shape_slice;
  GetShapeSlice(output_shape, axis, cut_value, &output_shape_slice);
  return std::vector<ShapeSliceInfo>{output_shape_slice};
}

void InferNodeShape::GetShapeSlice(const std::vector<size_t> &shape, size_t axis, size_t cut_value,
                                   ShapeSliceInfo *shape_slice) {
  if (axis >= shape.size()) {
    MS_LOG(EXCEPTION) << "Index out of range, shape is " << shape.size() << "-D, but got index " << axis;
  }
  if (cut_value == 0 || shape[axis] < cut_value) {
    MS_LOG(EXCEPTION) << "Cut length error, shape dim is " << shape[axis] << ", but got cut length " << cut_value;
  }
  shape_slice->tensor_idx = 0;
  for (size_t i = 0; i < shape.size(); ++i) {
    shape_slice->shape_range[i] = std::vector<DimRange>{};
  }

  size_t base_size = shape[axis] / cut_value;
  size_t len = shape[axis] % cut_value;
  size_t begin_index = 0;
  for (size_t dim = 0; dim < shape.size(); ++dim) {
    if (dim == axis) {
      for (size_t cut_idx = 0; cut_idx < cut_value; ++cut_idx) {
        size_t cut_size = cut_idx < len ? base_size + 1 : base_size;
        (void)shape_slice->shape_range[dim].emplace_back(begin_index, begin_index + cut_size);
        begin_index += cut_size;
      }
    } else {
      (void)shape_slice->shape_range[dim].emplace_back(0, shape[dim]);
    }
  }
}

void InferNodeShape::ConstructNodeCutInfo(size_t cut, size_t *new_cut) {
  MS_EXCEPTION_IF_NULL(new_cut);
  if (node_calc_info_->GetCutPlanNum() == 0) {
    MS_LOG(WARNING) << "No cut info for node " << node_->fullname_with_scope();
    return;
  }
  size_t max_cut = node_calc_info_->GetMaxCutNumOfNode();
  if (max_cut < cut) {
    MS_LOG(WARNING) << "Node [" << node_->fullname_with_scope() << "] has max cut num " << max_cut
                    << ", but got cut num " << cut;
    return;
  }

  for (size_t i = 0; i < node_calc_info_->GetCutPlanNum(); ++i) {
    size_t cur_max_cut = node_calc_info_->GetMaxCutNumOfCutPlan(i);
    if (cur_max_cut == 1) {
      continue;
    } else if (cur_max_cut == 0) {
      MS_LOG(WARNING) << "Get 0 cut in infer process for node " << node_->fullname_with_scope();
      continue;
    }

    CutPlan cut_plan;
    if (!node_calc_info_->GetCutPlan(i, &cut_plan)) {
      MS_LOG(WARNING) << "Get cut plan " << i << " for node [" << node_->fullname_with_scope() << "] failed.";
      continue;
    }
    if (cur_max_cut >= cut) {
      // if current cut plan can already split the cut number, add the cut plan and break
      used_cut_plan_.AddCutPlanAndCut(cut_plan, cut);
      break;
    }
    used_cut_plan_.AddCutPlanAndCut(cut_plan, cur_max_cut);
    cut = cut / cur_max_cut;
  }
  *new_cut = used_cut_plan_.GetNewCutNum();
}

void InferNodeShape::MergeAllCutPlans() {
  std::vector<int32_t> input_idx = used_cut_plan_.GetAllInputTensorIdx();
  std::vector<int32_t> output_idx = used_cut_plan_.GetAllOutputTensorIdx();
  std::vector<size_t> input_size_idx;
  std::vector<size_t> output_size_idx;
  std::transform(input_idx.begin(), input_idx.end(), std::back_inserter(input_size_idx), IntToSize);
  std::transform(output_idx.begin(), output_idx.end(), std::back_inserter(output_size_idx), IntToSize);
  node_slice_info_->Init(input_size_idx, output_size_idx, node_);
}

void InferNodeShape::FillOutputShapeRange(size_t cut_plan_idx, std::vector<ShapeSliceInfo> *output_shape_slices) {
  MS_EXCEPTION_IF_NULL(output_shape_slices);
  auto cut_plan = used_cut_plan_.GetCutPlan(cut_plan_idx);
  size_t cut = used_cut_plan_.GetCutNum(cut_plan_idx);
  // Update output tensors' slice range result, use the biggest result of peer inputs or null if not found
  size_t output_num = common::AnfAlgo::GetOutputTensorNum(node_);
  for (size_t output_idx = 0; output_idx < output_num; ++output_idx) {
    // not process the output tensor which is not to be cut
    if (!InferShapeUtils::IsCutOutputTensor(cut_plan, SizeToInt(output_idx))) {
      MS_LOG(INFO) << "Node [" << node_->fullname_with_scope() << "] don't cut " << output_idx << "th output.";
      continue;
    }
    ShapeSliceInfo output_shape_slice;
    output_shape_slice.tensor_idx = output_idx;
    auto cut_axis = InferShapeUtils::GetAxisOfOutputTensor(cut_plan, SizeToInt(output_idx));
    for (auto axis : cut_axis) {
      // TODO(hs): get peer input's rangevec
      output_shape_slice.shape_range[axis] = {};
    }
    output_shape_slices->push_back(output_shape_slice);
  }
  node_slice_info_->UpdateOutputTensorSlices(cut, output_shape_slices);
}

bool InferNodeShape::GetReduceInputTensorShape(const CutPlan &cut_plan, size_t cut,
                                               std::vector<ShapeSliceInfo> *input_shape_slices) {
  MS_EXCEPTION_IF_NULL(input_shape_slices);
  std::vector<int64_t> axes;
  for (const auto &in_tensor_cut : cut_plan.in_tensor_cuts) {
    size_t in_tensor_idx = IntToSize(in_tensor_cut.tensor_idx);
    ShapeSliceInfo in_shape_slice;
    in_shape_slice.tensor_idx = in_tensor_idx;
    auto shape = AnfAlgo::GetInputDeviceShape(node_, in_tensor_idx);
    axes = in_tensor_cut.axes;
    if (axes.size() != 1) {
      MS_LOG(ERROR) << "Invalid cut axis size, should be 1, but got " << axes.size();
      return false;
    }
    size_t axis = LongToSize(axes[0]);
    if (axis > shape.size()) {
      MS_LOG(ERROR) << "Axis out of range, shape size is " << shape.size() << ", but got axis " << axis;
      return false;
    }
    std::vector<DimRange> dim_range_vec;
    if (!InferShapeUtils::ConvertShape2ShapeRange(shape[axis], cut, &dim_range_vec)) {
      MS_LOG(ERROR) << "ConvertShape2ShapeRange failed!";
      return false;
    }
    in_shape_slice.shape_range[axis] = dim_range_vec;
    input_shape_slices->push_back(in_shape_slice);
  }
  node_slice_info_->UpdateInputTensorSlices(cut, input_shape_slices);

  for (const auto &out_tensor_cut : cut_plan.out_tensor_cuts) {
    TensorReduceInfo tensor_reduce_info;
    tensor_reduce_info.tensor_idx = out_tensor_cut.tensor_idx;
    tensor_reduce_info.reduce_type = out_tensor_cut.reduce_type;
    tensor_reduce_info.axis = axes[0];
    tensor_reduce_infos_.push_back(tensor_reduce_info);
  }
  MS_LOG(INFO) << "Node [" << node_->fullname_with_scope() << "] cut be reduce.";
  node_slice_info_->set_tensor_reduce_infos(tensor_reduce_infos_);
  return true;
}

bool InferNodeShape::GetNodeOutputCutSlices(
  const std::vector<ShapeSliceInfo> &output_shape_slices, size_t cut, size_t cut_idx,
  std::map<size_t, std::vector<std::vector<std::vector<size_t>>>> *node_output_slices) {
  MS_EXCEPTION_IF_NULL(node_output_slices);
  // Transform output_shape_slices(tensor_idx, axis, cut_idx, range) to node_output_slices(tensor_idx, cut_idx, axis,
  // range)
  for (size_t cut_output_idx = 0; cut_output_idx < output_shape_slices.size(); ++cut_output_idx) {
    const auto &output_shape_range = output_shape_slices[cut_output_idx].shape_range;
    // TODO(hs): only support one axis cut in one cutplan now
    if (output_shape_range.size() != 1) {
      MS_LOG(WARNING) << "Currently can only cut one axis in one cut plan, but got " << output_shape_range.size()
                      << " axis.";
      return false;
    }
    size_t tensor_idx = output_shape_slices[cut_output_idx].tensor_idx;
    const auto &output_shape = AnfAlgo::GetOutputDeviceShape(node_, tensor_idx);
    std::vector<std::vector<size_t>> slice_shape_range;
    for (auto [axis, range_vec] : output_shape_range) {
      // TODO(ycj): Currently only support one axis cut(output_shape_range.size = 1), if there is multi axis cut in one
      // cut plan, need op to support first, and then modify ConvertShapeRange2SliceShapeRange
      if (axis >= output_shape.size()) {
        MS_LOG(WARNING) << "Axis out of range, got shape size [" << output_shape.size() << "] and axis [" << axis
                        << "].";
        return false;
      }
      if (range_vec.empty()) {
        if (!InferShapeUtils::ConvertShape2ShapeRange(output_shape[axis], cut, &range_vec)) {
          MS_LOG(ERROR) << "ConvertShape2ShapeRange failed.";
          return false;
        }
      }
      if (cut_idx >= range_vec.size()) {
        MS_LOG(WARNING) << "Cut idx out of range, got shape range size [" << range_vec.size() << "] and cut idx ["
                        << cut_idx << "].";
        return false;
      }
      InferShapeUtils::ConvertShapeRange2SliceShapeRange(range_vec[cut_idx], output_shape, axis, &slice_shape_range);
    }
    if (node_output_slices->find(tensor_idx) == node_output_slices->end()) {
      std::vector<std::vector<std::vector<size_t>>> curr_slice_vec{slice_shape_range};
      (*node_output_slices)[tensor_idx] = curr_slice_vec;
    } else {
      (*node_output_slices)[tensor_idx].push_back(slice_shape_range);
    }
  }
  return true;
}

bool InferNodeShape::GetOutputCutSlice(const std::vector<ShapeSliceInfo> &output_shape_slices, size_t cut,
                                       size_t cut_idx,
                                       std::map<size_t, std::vector<std::vector<size_t>>> *output_cut_slice) {
  MS_EXCEPTION_IF_NULL(output_cut_slice);
  // Collect cut slice from output_shape_slices(tensor_idx, axis, cut_idx, range) to output_cut_slice(tensor_idx, axis,
  // range)
  for (size_t cut_output_idx = 0; cut_output_idx < output_shape_slices.size(); ++cut_output_idx) {
    const auto &output_shape_range = output_shape_slices[cut_output_idx].shape_range;
    // TODO(hs): only support one axis cut in one cutplan now
    if (output_shape_range.size() != 1) {
      MS_LOG(WARNING) << "Can only cut one axis in one cut plan, but got " << output_shape_range.size() << " axis.";
      return false;
    }
    size_t tensor_idx = output_shape_slices[cut_output_idx].tensor_idx;
    const auto &output_shape = AnfAlgo::GetOutputDeviceShape(node_, tensor_idx);
    std::vector<std::vector<size_t>> slice_shape_range;
    for (auto [axis, range_vec] : output_shape_range) {
      // TODO(ycj): Currently only support one axis cut(output_shape_range.size = 1), if there is multi axis cut in one
      // cut plan, need op to support first, and then modify ConvertShapeRange2SliceShapeRange
      if (axis >= output_shape.size()) {
        MS_LOG(WARNING) << "Axis out of range, got shape size [" << output_shape.size() << "] and axis [" << axis
                        << "].";
        return false;
      }
      if (range_vec.empty()) {
        if (!InferShapeUtils::ConvertShape2ShapeRange(output_shape[axis], cut, &range_vec)) {
          MS_LOG(ERROR) << "ConvertShape2ShapeRange failed.";
          return false;
        }
      }
      if (cut_idx >= range_vec.size()) {
        MS_LOG(WARNING) << "Cut idx out of range, got shape range size [" << range_vec.size() << "] and cut idx ["
                        << cut_idx << "].";
        return false;
      }
      InferShapeUtils::ConvertShapeRange2SliceShapeRange(range_vec[cut_idx], output_shape, axis, &slice_shape_range);
    }
    (*output_cut_slice)[tensor_idx] = slice_shape_range;
  }
  return true;
}

bool InferNodeShape::CallInferDataSlice(const SliceTensorMap &output_slices, SliceTensorMap *input_slices) {
  auto infer_func = GetInferSliceFunc(node_);
  if (infer_func == nullptr) {
    MS_LOG(WARNING) << "Op [" << common::AnfAlgo::GetCNodeName(node_)
                    << "] has no InferDataSlice impl currently, skip infer.";
    return false;
  }

  return infer_func(node_, output_slices, input_slices);
}

bool InferNodeShape::UpdateInputShapeSlice(const SliceTensorMap &input_cut_slice, const CutPlan &cut_plan,
                                           std::vector<ShapeSliceInfo> *input_shape_slices) {
  for (const auto &in_tensor_cut : cut_plan.in_tensor_cuts) {
    if (in_tensor_cut.axes.size() != 1) {
      MS_LOG(WARNING) << "Currently can only cut one axis in one cut plan, but got " << in_tensor_cut.axes.size()
                      << " axis.";
      return false;
    }
    size_t input_slice_vec_idx;
    if (!GetUsedTensorSliceIdx(*input_shape_slices, in_tensor_cut.tensor_idx, &input_slice_vec_idx)) {
      MS_LOG(WARNING) << "Invalid tensor idx " << in_tensor_cut.tensor_idx;
      return false;
    }
    for (int64_t ax : in_tensor_cut.axes) {
      if (ax < 0) {
        MS_LOG(WARNING) << "Invalid axis " << ax;
        return false;
      }
      const auto &cut_slice = input_cut_slice.at(in_tensor_cut.tensor_idx);
      size_t axis = LongToSize(ax);
      if (axis >= cut_slice.size()) {
        MS_LOG(WARNING) << "Axis out of range, got cut slice shape size [" << cut_slice.size() << "] and axis [" << axis
                        << "].";
        return false;
      }
      if (cut_slice[axis].size() < 2) {
        MS_LOG(WARNING) << "Cut slice dimrange has wrong size " << cut_slice[axis].size() << ", should be 2.";
        return false;
      }
      (*input_shape_slices)[input_slice_vec_idx].shape_range[axis].emplace_back(cut_slice[axis][0], cut_slice[axis][1]);
    }
  }
  return true;
}

bool InferNodeShape::CallOpInferShape(const std::vector<ShapeSliceInfo> &output_shape_slices, const CutPlan &cut_plan,
                                      size_t cut, std::vector<ShapeSliceInfo> *input_shape_slices) {
  MS_EXCEPTION_IF_NULL(input_shape_slices);
  for (const auto &in_tensor_cut : cut_plan.in_tensor_cuts) {
    ShapeSliceInfo in_shape_slice;
    in_shape_slice.tensor_idx = IntToSize(in_tensor_cut.tensor_idx);
    input_shape_slices->push_back(in_shape_slice);
  }

  // TODO(ycj): Axis slice method
  bool axis_type_ret = GetUsedAxisTypeInfoStub();
  // tensor_idx : cut_idx, axis, range
  std::map<size_t, std::vector<std::vector<std::vector<size_t>>>> node_output_slices;
  for (size_t cut_idx = 0; cut_idx < cut; ++cut_idx) {
    if (!GetNodeOutputCutSlices(output_shape_slices, cut, cut_idx, &node_output_slices)) {
      MS_LOG(WARNING) << "Get node output cut slice failed.";
      return false;
    }
    // tensor_idx : axis, range
    SliceTensorMap output_cut_slice;
    SliceTensorMap input_cut_slice;
    if (!GetOutputCutSlice(output_shape_slices, cut, cut_idx, &output_cut_slice)) {
      MS_LOG(WARNING) << "Get output cut slice failed.";
      return false;
    }
    if (axis_type_ret) {
      // TODO(ycj): Axis slice method
    } else {
      if (!CallInferDataSlice(output_cut_slice, &input_cut_slice)) {
        MS_LOG(WARNING) << "CallInferDataSlice failed!";
        return false;
      }
    }
    if (!UpdateInputShapeSlice(input_cut_slice, cut_plan, input_shape_slices)) {
      MS_LOG(WARNING) << "UpdateInputShapeSlice failed!";
      return false;
    }
  }

  if (cut != 1 && !axis_type_ret) {
    data_slice_vec_.push_back(node_output_slices);
  }
  return true;
}

void InferNodeShape::InferInputTensorShape(size_t cut_plan_idx,
                                           const std::vector<ShapeSliceInfo> &output_shape_slices) {
  size_t cut = used_cut_plan_.GetCutNum(cut_plan_idx);
  if (cut == 0) {
    MS_LOG(INFO) << "Node [" << node_->fullname_with_scope() << "]'s cut num is 0, no need to infer input shape.";
    return;
  }

  std::vector<ShapeSliceInfo> input_shape_slices;
  auto cut_plan = used_cut_plan_.GetCutPlan(cut_plan_idx);
  // process reduce
  if (cut_plan.is_reduce) {
    if (!GetReduceInputTensorShape(cut_plan, cut, &input_shape_slices)) {
      MS_LOG(EXCEPTION) << "Node [" << node_->fullname_with_scope() << "] can not get reduce input shape.";
    }
    return;
  }
  // call infer shape
  if (CallOpInferShape(output_shape_slices, cut_plan, cut, &input_shape_slices)) {
    node_slice_info_->UpdateInputTensorSlices(cut, &input_shape_slices);
    node_slice_info_->set_data_slice_vec(data_slice_vec_);
    return;
  }
  // TODO(ycj): call attempt infer shape
  MS_LOG(EXCEPTION) << "Node [" << node_->fullname_with_scope() << "] CallOpInferShape failed!";
}

void InferNodeShape::InferSingleNode() {
  for (size_t i = 0; i < used_cut_plan_.GetCutPlanNum(); ++i) {
    std::vector<ShapeSliceInfo> output_shape_slices;
    FillOutputShapeRange(i, &output_shape_slices);
    InferInputTensorShape(i, output_shape_slices);
  }
}

NodeSliceInfoPtr InferNodeShape::Process() {
  MergeAllCutPlans();
  InferSingleNode();
  return node_slice_info_;
}

bool InferShape::InferShapeForFFTS(const KernelGraphPtr &graph, const std::vector<CNodePtr> &nodes,
                                   const std::vector<size_t> &cuts,
                                   const HashMap<AnfNodePtr, NodeCalcInfoPtr> &node_calc_info_map,
                                   HashMap<AnfNodePtr, NodeSliceInfoPtr> *node_slice_info_map) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node_slice_info_map);
  MS_LOG(INFO) << "FFTSPlus start infer shape for graph: " << graph->graph_id() << ".";
  if (nodes.size() != cuts.size()) {
    MS_LOG(ERROR) << "Mismatch size of nodes and cuts, got nodes size: " << nodes.size()
                  << ", cuts size: " << cuts.size();
    return false;
  }

  for (size_t i = 0; i < nodes.size(); ++i) {
    auto &node = nodes[i];
    if (node_calc_info_map.find(node) == node_calc_info_map.end()) {
      MS_LOG(WARNING) << "Can not find node[" << node->fullname_with_scope() << "] in calc info map.";
      continue;
    }
    auto infer_node_shape = std::make_shared<InferNodeShape>(node, node_calc_info_map.at(node));
    // TODO(tbd): ConstructNodeCutInfo input
    size_t new_cut;
    infer_node_shape->ConstructNodeCutInfo(cuts[i], &new_cut);
    auto node_slice_info = infer_node_shape->Process();
    node_slice_info_map->emplace(node, node_slice_info);
  }
  MS_LOG(INFO) << "FFTSPlus end infer shape for graph: " << graph->graph_id() << ".";
  return true;
}

// TODO(ycj): 正式函数
void InferShape::InferShapeForFFTSStub(const KernelGraphPtr &graph, const FFTSKnowledgeLibPtr &knowledge_lib,
                                       HashMap<AnfNodePtr, NodeSliceInfoPtr> *node_slice_info_map) {
  auto nodes = TopoSort(graph->get_return());
  auto infer_node_shape = std::make_shared<InferNodeShape>();
  // slice all real cnode
  for (auto &node : nodes) {
    FFTSNodeInfo node_info;
    if (AnfUtils::IsRealCNodeKernel(node) && knowledge_lib->GetNodeInfo(node->fullname_with_scope(), &node_info)) {
      auto cnode = node->cast<CNodePtr>();
      auto node_slice_info = std::make_shared<NodeSliceInfo>();
      node_slice_info->Init(cnode);
      auto input_shape_slices =
        infer_node_shape->InferNodeInputShapeStub(cnode, node_info.cut_type[0], node_info.cut_value[0]);
      auto output_shape_slices =
        infer_node_shape->InferNodeOutputShapeStub(cnode, node_info.cut_type[0], node_info.cut_value[0]);
      node_slice_info->set_scope_id(node_info.scope_id);
      node_slice_info->UpdateInputTensorSlices(node_info.cut_value[0], &input_shape_slices);
      node_slice_info->UpdateOutputTensorSlices(node_info.cut_value[0], &output_shape_slices);
      node_slice_info_map->emplace(cnode, node_slice_info);
    }
  }
}
}  // namespace opt
}  // namespace mindspore
