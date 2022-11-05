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
#include "kernel/kernel.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "plugin/device/ascend/kernel/tbe/tbe_kernel_mod.h"
#include "plugin/device/ascend/kernel/tbe/tiling/op_tiling_adapter.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/op_cut_info_utils.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/infer_shape_utils.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/attempt_infer_shape.h"
#include "graph/operator_factory_impl.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/attr_utils.h"
#include "graph/debug/ge_attr_define.h"

namespace mindspore {
namespace opt {
namespace {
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

std::vector<std::vector<int64_t>> GetSliceRangeInKernel(const std::vector<std::vector<int64_t>> &graph_slice_range) {
  auto kernel_slice_range = graph_slice_range;
  for (auto &range : kernel_slice_range) {
    if (range.size() > 1) {
      --range[1];
    }
  }
  return kernel_slice_range;
}

std::vector<std::vector<int64_t>> GetSliceRangeInGraph(const std::vector<std::vector<int64_t>> &kernel_slice_range) {
  auto graph_slice_range = kernel_slice_range;
  for (auto &range : graph_slice_range) {
    if (range.size() > 1) {
      ++range[1];
    }
  }
  return graph_slice_range;
}
}  // namespace

InferNodeShape::InferNodeShape(const CNodePtr &node, const NodeCutPlanInfoPtr &node_cut_plan_info) {
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(node_cut_plan_info);
  node_ = node;
  node_cut_plan_info_ = node_cut_plan_info;
  node_slice_info_ = std::make_shared<NodeSliceInfo>();
}

void InferNodeShape::MergeAllCutPlans() {
  std::vector<int32_t> input_idx = node_cut_plan_info_->GetAllInputTensorIdx();
  std::vector<int32_t> output_idx = node_cut_plan_info_->GetAllOutputTensorIdx();
  std::vector<size_t> input_size_idx;
  std::vector<size_t> output_size_idx;
  std::transform(input_idx.begin(), input_idx.end(), std::back_inserter(input_size_idx), IntToSize);
  std::transform(output_idx.begin(), output_idx.end(), std::back_inserter(output_size_idx), IntToSize);
  node_slice_info_->Init(input_size_idx, output_size_idx, node_);
}

bool InferNodeShape::FillOutputShapeRange(size_t cut_plan_idx, std::vector<ShapeSliceInfo> *output_shape_slices) {
  MS_EXCEPTION_IF_NULL(output_shape_slices);
  CutPlan cut_plan;
  if (!node_cut_plan_info_->GetCutPlan(cut_plan_idx, &cut_plan)) {
    MS_LOG(WARNING) << "Current cut plan idx " << cut_plan_idx << " is invalid.";
    return false;
  }
  size_t cut = node_cut_plan_info_->GetCutNum(cut_plan_idx);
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
  return true;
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

bool InferNodeShape::GetOutputCutSlice(const std::vector<ShapeSliceInfo> &output_shape_slices, size_t cut,
                                       size_t cut_idx, SliceTensorMap *output_cut_slice) const {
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
    std::vector<std::vector<int64_t>> slice_shape_range;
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
          MS_LOG(WARNING) << "ConvertShape2ShapeRange failed.";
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

bool InferNodeShape::SetInputSlice(const ::ge::AxisTypeInfo &axis_type_info, const SliceTensorVec &input_slice_vec,
                                   SliceTensorMap *input_slices) const {
  if (input_slice_vec.size() == axis_type_info.GetRelateInputs().size()) {
    for (size_t tensor_slice_idx = 0; tensor_slice_idx < input_slice_vec.size(); ++tensor_slice_idx) {
      size_t tensor_idx =
        AnfAlgo::GetInputIndexInGraph(node_, LongToSize(axis_type_info.GetRelateInputs()[tensor_slice_idx].first));
      if (tensor_idx >= common::AnfAlgo::GetInputTensorNum(node_)) {
        MS_LOG(INFO) << "Input index " << tensor_idx << " out of range.";
        return false;
      }
      input_slices->emplace(tensor_idx, input_slice_vec.at(tensor_idx));
    }
  }
  return true;
}

bool InferNodeShape::InferAxisSlice(const SliceTensorMap &output_slices, const ::ge::AxisTypeInfo &axis_type_info,
                                    SliceTensorMap *input_slices) const {
  // cut tensor : axis : shape range
  SliceTensorVec output_slice_vec;
  for (const auto &output_cut_tensor : axis_type_info.GetRelateOutputs()) {
    auto output_idx = AnfAlgo::GetInputIndexInGraph(node_, output_cut_tensor.first);
    if (output_slices.find(output_idx) == output_slices.cend()) {
      MS_LOG(INFO) << "Can not find output index " << output_idx << " in output_slices.";
      return false;
    }
    output_slice_vec.emplace_back(output_slices.at(output_idx));
  }
  // create ge operator
  ::ge::ComputeGraphPtr ge_graph = std::make_shared<::ge::ComputeGraph>("default");
  device::tiling::OpTilingCalculateAdapter op_converter;
  AnfAlgo::SetKernelMod(std::make_shared<kernel::TbeKernelMod>(std::make_shared<kernel::KernelPack>()), node_.get());
  auto ge_op = op_converter.AnfNodeToGeOperatorAdapter(node_, &ge_graph, std::map<uint32_t, tensor::TensorPtr>{}, "");
  AnfAlgo::SetKernelMod(nullptr, node_.get());

  // call registered op infer func
  auto op_infer_axis_slice_func = ::ge::OperatorFactoryImpl::GetInferAxisSliceFunc(ge_op.GetOpType());
  SliceTensorVec input_slice_vec;
  if (op_infer_axis_slice_func != nullptr) {
    auto ret = op_infer_axis_slice_func(ge_op, axis_type_info, output_slice_vec, input_slice_vec);
    if (ret != 0) {
      MS_LOG(INFO) << "Call specific InferAxisSlice function failed, node: " << node_->fullname_with_scope();
      return false;
    }
    if (!SetInputSlice(axis_type_info, input_slice_vec, input_slices)) {
      MS_LOG(INFO) << "Set input axis slice failed, node: " << node_->fullname_with_scope();
      return false;
    }
    MS_LOG(INFO) << "Call specific InferAxisSlice function succeed, node: " << node_->fullname_with_scope();
    return true;
  }

  // call common infer func with data slice factory
  auto data_slice_infer_func = DataAxisSliceFactory::GetInstance().GetInferAxisFunc(axis_type_info.GetAxisType());
  if (data_slice_infer_func != nullptr) {
    auto ret = data_slice_infer_func(node_, axis_type_info, output_slice_vec, &input_slice_vec);
    if (ret != 0) {
      MS_LOG(INFO) << "Call InferAxisSlice function from slice factory failed, node: " << node_->fullname_with_scope();
      return false;
    }
    if (!SetInputSlice(axis_type_info, input_slice_vec, input_slices)) {
      MS_LOG(INFO) << "Set input axis slice failed, node: " << node_->fullname_with_scope();
      return false;
    }
    MS_LOG(INFO) << "Call InferAxisSlice function from slice factory succeed, node: " << node_->fullname_with_scope();
    return true;
  }
  return false;
}

bool InferNodeShape::CallInferDataSliceFromCANN(const SliceTensorMap &output_slices,
                                                SliceTensorMap *input_slices) const {
  // create ge operator
  ::ge::ComputeGraphPtr ge_graph = std::make_shared<::ge::ComputeGraph>("default");
  device::tiling::OpTilingCalculateAdapter op_converter;
  AnfAlgo::SetKernelMod(std::make_shared<kernel::TbeKernelMod>(std::make_shared<kernel::KernelPack>()), node_.get());
  auto ge_op = op_converter.AnfNodeToGeOperatorAdapter(node_, &ge_graph, std::map<uint32_t, tensor::TensorPtr>{}, "");
  AnfAlgo::SetKernelMod(nullptr, node_.get());
  auto op_desc = ::ge::OpDescUtils::GetOpDescFromOperator(ge_op);

  // set output tensor data slice
  for (const auto &index_with_slice_shape : output_slices) {
    size_t real_index = AnfAlgo::GetInputIndexInKernel(node_, index_with_slice_shape.first);
    auto output_tensor_desc = op_desc->MutableOutputDesc(real_index);
    if (!::ge::AttrUtils::SetListListInt(output_tensor_desc, ::ge::ATTR_NAME_DATA_SLICE,
                                         GetSliceRangeInKernel(index_with_slice_shape.second))) {
      MS_LOG(INFO) << "Set output tensor slice shape attr failed, node: " << node_->fullname_with_scope();
      return false;
    }
  }

  // call InferDataSlice
  auto cann_infer_func = ::ge::OperatorFactoryImpl::GetInferDataSliceFunc(ge_op.GetOpType());
  if (cann_infer_func == nullptr) {
    MS_LOG(INFO) << "Cannot find InferDataSlice function from CANN, node: " << node_->fullname_with_scope();
    return false;
  }
  auto status = cann_infer_func(ge_op);
  if (status != 0) {
    MS_LOG(INFO) << "Call InferDataSlice function from CANN failed, node: " << node_->fullname_with_scope();
    return false;
  }

  // get input tensor data slice
  size_t input_tensor_size = op_desc->GetAllInputsSize();
  for (size_t i = 0; i < input_tensor_size; ++i) {
    auto input_tensor_desc = op_desc->MutableInputDesc(i);
    std::vector<std::vector<int64_t>> input_shape_slice;
    if (::ge::AttrUtils::GetListListInt(input_tensor_desc, ::ge::ATTR_NAME_DATA_SLICE, input_shape_slice)) {
      size_t graph_index = AnfAlgo::GetInputIndexInGraph(node_, i);
      (*input_slices)[graph_index] = GetSliceRangeInGraph(input_shape_slice);
    }
  }

  return true;
}

bool InferNodeShape::CallInferDataSlice(const SliceTensorMap &output_slices, SliceTensorMap *input_slices) const {
  // firstly, call InferDataSlice from cann
  if (CallInferDataSliceFromCANN(output_slices, input_slices)) {
    MS_LOG(INFO) << "Call InferDataSlice from cann succeed for node " << node_->fullname_with_scope();
    return true;
  }

  // secondly, call InferDataSlice from self-defined
  auto infer_func = GetInferSliceFunc(node_);
  if (infer_func == nullptr) {
    MS_LOG(INFO) << "Op [" << common::AnfAlgo::GetCNodeName(node_)
                 << "] has no InferDataSlice impl currently, skip infer.";
    return false;
  }

  return infer_func(node_, output_slices, input_slices);
}

bool InferNodeShape::UpdateInputShapeSlice(const SliceTensorMap &input_cut_slice, const CutPlan &cut_plan,
                                           std::vector<ShapeSliceInfo> *input_shape_slices) const {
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
                                      size_t cut, std::vector<ShapeSliceInfo> *input_shape_slices) const {
  MS_EXCEPTION_IF_NULL(input_shape_slices);
  for (const auto &in_tensor_cut : cut_plan.in_tensor_cuts) {
    ShapeSliceInfo in_shape_slice;
    in_shape_slice.tensor_idx = IntToSize(in_tensor_cut.tensor_idx);
    input_shape_slices->push_back(in_shape_slice);
  }

  auto axis_type_ret = OpCutInfoUtils::GetUsedAxisTypeInfo(node_, cut_plan);
  for (size_t cut_idx = 0; cut_idx < cut; ++cut_idx) {
    // tensor_idx : axis, range
    SliceTensorMap output_cut_slice;
    SliceTensorMap input_cut_slice;
    if (!GetOutputCutSlice(output_shape_slices, cut, cut_idx, &output_cut_slice)) {
      MS_LOG(WARNING) << "Get output cut slice failed.";
      return false;
    }
    if (axis_type_ret.has_value()) {
      // call InferAxisSlice func
      if (!InferAxisSlice(output_cut_slice, axis_type_ret.value(), &input_cut_slice)) {
        MS_LOG(INFO) << "Call InferAxisSlice failed for node " << node_->fullname_with_scope() << ".";
        return false;
      }
    } else {
      // call InferDataSlice func
      if (!CallInferDataSlice(output_cut_slice, &input_cut_slice)) {
        MS_LOG(INFO) << "Call InferDataSlice failed for node " << node_->fullname_with_scope() << ".";
        return false;
      }
    }
    if (!UpdateInputShapeSlice(input_cut_slice, cut_plan, input_shape_slices)) {
      MS_LOG(WARNING) << "UpdateInputShapeSlice failed!";
      return false;
    }
  }
  return true;
}

bool InferNodeShape::InferInputTensorShape(size_t cut_plan_idx, std::vector<ShapeSliceInfo> *output_shape_slices) {
  size_t cut = node_cut_plan_info_->GetCutNum(cut_plan_idx);
  if (cut == 0) {
    MS_LOG(INFO) << "Node [" << node_->fullname_with_scope() << "]'s cut num is 0, no need to infer input shape.";
    return true;
  }

  std::vector<ShapeSliceInfo> input_shape_slices;
  CutPlan cut_plan;
  if (!node_cut_plan_info_->GetCutPlan(cut_plan_idx, &cut_plan)) {
    MS_LOG(WARNING) << "Current cut plan idx " << cut_plan_idx << " is invalid.";
    return false;
  }
  // process reduce
  if (cut_plan.is_reduce) {
    if (!GetReduceInputTensorShape(cut_plan, cut, &input_shape_slices)) {
      MS_LOG(WARNING) << "Node [" << node_->fullname_with_scope() << "] can not get reduce input shape.";
      return false;
    }
    return true;
  }
  // call infer data slice
  if (CallOpInferShape(*output_shape_slices, cut_plan, cut, &input_shape_slices)) {
    node_slice_info_->UpdateInputTensorSlices(cut, &input_shape_slices);
    return true;
  }
  // call infer data slice failed, try to call attempt infer shape
  MS_LOG(INFO) << "Call InferShape failed, try to call AttemptInferShape.";
  input_shape_slices.clear();
  AttemptInferShape attempt_infer_shape(node_);
  if (!attempt_infer_shape.UpdateShapeSliceInfoByForwardInfer(cut, cut_plan, output_shape_slices,
                                                              &input_shape_slices)) {
    MS_LOG(INFO) << "Call AttemptInferShape failed for node " << node_->fullname_with_scope() << ".";
    return false;
  }
  MS_LOG(INFO) << "Call AttemptInferShape succeed for node " << node_->fullname_with_scope() << ".";
  node_slice_info_->UpdateInputTensorSlices(cut, &input_shape_slices);
  return true;
}

bool InferNodeShape::InferSingleNode() {
  for (size_t i = 0; i < node_cut_plan_info_->GetCutPlanNum(); ++i) {
    std::vector<ShapeSliceInfo> output_shape_slices;
    if (!FillOutputShapeRange(i, &output_shape_slices)) {
      return false;
    }
    if (!InferInputTensorShape(i, &output_shape_slices)) {
      return false;
    }
  }
  return true;
}

NodeSliceInfoPtr InferNodeShape::Process() {
  MS_LOG(INFO) << "Start to infer slice shape for node " << node_->fullname_with_scope();
  // MergeAllCutPlans();
  node_slice_info_->Init(node_);
  if (!InferSingleNode()) {
    return nullptr;
  }
  return node_slice_info_;
}

bool InferShape::InferShapeForFFTS(const KernelGraphPtr &graph, const std::vector<CNodePtr> &nodes,
                                   const FFTSKnowledgeLibPtr &knowledge_lib,
                                   const FFTSCutPlanInfo &node_cut_plan_info_map,
                                   HashMap<AnfNodePtr, NodeSliceInfoPtr> *node_slice_info_map) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node_slice_info_map);
  MS_LOG(INFO) << "FFTSPlus start infer shape for graph: " << graph->graph_id() << ".";
  for (size_t i = 0; i < nodes.size(); ++i) {
    auto node = nodes[i];
    auto node_cut_plan = node_cut_plan_info_map.at(node->fullname_with_scope());
    auto infer_node_shape = std::make_shared<InferNodeShape>(node, node_cut_plan);
    auto node_slice_info = infer_node_shape->Process();
    if (node_slice_info != nullptr) {
      node_slice_info_map->emplace(node, node_slice_info);
    }
  }
  MS_LOG(INFO) << "FFTSPlus end infer shape for graph: " << graph->graph_id() << ".";
  return true;
}
}  // namespace opt
}  // namespace mindspore
