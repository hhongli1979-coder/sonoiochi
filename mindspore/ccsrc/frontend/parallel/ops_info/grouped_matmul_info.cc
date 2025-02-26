/**
 * Copyright 2019-2024 Huawei Technologies Co., Ltd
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

#include "frontend/parallel/ops_info/grouped_matmul_info.h"

#include <algorithm>
#include <functional>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "mindspore/ops/op_def/sequence_ops.h"
#include "ir/value.h"
#include "frontend/parallel/auto_parallel/graph_costmodel.h"
#include "frontend/parallel/graph_util/generate_graph.h"
#include "frontend/parallel/device_manager.h"
#include "frontend/parallel/device_matrix.h"
#include "frontend/parallel/dynamic_creator.h"
#include "frontend/parallel/tensor_layout/tensor_redistribution.h"

namespace mindspore {
namespace parallel {
/*
separated means the size of tensorlist not equal 1.
integrated means the size of tensorlist is 1.
split_item        inputs     weight      outputs
      0:      separated     separated    separated
      1:     integrated     b, k, n      separated
      2:      separated     separated    integrated
      3:     integrated     b, k, n      integrated
*/
constexpr size_t kInputX = 0;
constexpr size_t kInputWeight = 1;
constexpr size_t kInputBias = 2;
constexpr size_t kInputScale = 3;
constexpr size_t kInputOffset = 4;
constexpr size_t kInputAntiquantScale = 5;
constexpr size_t kInputAntiquantOffset = 6;
// optional
constexpr size_t kInputGroupList = 7;
// attr
constexpr size_t kInputSplitItem = 8;
// output
constexpr size_t kOutputY = 0;
// TensorShape
constexpr size_t gmmTensor2D = 2;
constexpr size_t gmmTensor3D = 3;
constexpr size_t gmmTensor4D = 4;

constexpr size_t grouplist_dp_idx = 2;

Status GroupedMatmulInfo::InferMirrorOpsByLayout() {
  mirror_ops_.clear();
  if (inputs_shape_new_.empty()) {
    MS_LOG(INFO) << name_ << ": The inputs size is empty";
    return SUCCESS;
  }

  bool group_is_empty = true;
  for (size_t i = 0; i < inputs_tensor_info_new_.size(); ++i) {
    auto tensor_info = inputs_tensor_info_new_[i];
    if (tensor_info->is_list()) {
      if (InferOperatorVectorListForShapeList(tensor_info, SizeToLong(i), &mirror_ops_new_, &group_is_empty) !=
          SUCCESS) {
        MS_LOG(ERROR) << name_ << ": InferOperatorVectorListForShapeList failed";
        return FAILED;
      }
      OperatorVector temp_mirror_op;
      mirror_ops_.push_back(temp_mirror_op);
    } else {
      if (tensor_info->GetValue() == TensorInfo()) {
        mirror_ops_new_.emplace_back(std::make_shared<OperatorVectorValue>(OperatorVector()));
        mirror_ops_.emplace_back(OperatorVector());
        continue;
      }
      if (InferOperatorVectorValueForShapeValue(tensor_info, SizeToLong(i), &mirror_ops_new_, &mirror_ops_,
                                                &group_is_empty) != SUCCESS) {
        MS_LOG(ERROR) << name_ << ": InferOperatorVectorValueForShapeValue failed";
        return FAILED;
      }
    }
  }
  if (group_is_empty) {
    mirror_ops_new_.clear();
    MS_LOG(INFO) << name_ << ": No need to insert mirror ops";
  }
  return SUCCESS;
}

Status GroupedMatmulInfo::InferOperatorVectorValueForShapeValue(const TensorInfoBasePtr &tensor_info,
                                                                const int64_t &input_idx,
                                                                std::vector<OperatorVectorBasePtr> *mirror_ops_new,
                                                                MirrorOps *mirror_ops, bool *group_is_empty) {
  auto input_tensor_layout = tensor_info->GetValue().tensor_layout();
  auto repeated_rank_list = input_tensor_layout.InferRepeatedGroup();

  OperatorVector mirror_op;
  if (repeated_rank_list.size() == 1) {
    MS_LOG(INFO) << name_ << ": The mirror group is empty, the input index is " << input_idx;
    mirror_ops_new->emplace_back(std::make_shared<OperatorVectorValue>(mirror_op));
    mirror_ops->emplace_back(mirror_op);
    return SUCCESS;
  }
  if (is_auto_parallel_) {
    if (g_device_manager->CheckDeviceList(repeated_rank_list) != SUCCESS) {
      MS_LOG(INFO) << name_ << ": Try to create communication group : " << repeated_rank_list
                   << " failed in auto parallel mode, "
                      "this error can be ignored in parallel strategies searching step";
      return FAILED;
    }
    return SUCCESS;
  }

  Group mirror_group;
  if (g_device_manager->CreateGroup(repeated_rank_list, &mirror_group) != SUCCESS) {
    MS_LOG(ERROR) << name_
                  << ": Create communication group by tensor_map failed, the rank_list is: " << repeated_rank_list
                  << ", the full_name of node is: " << cnode_->fullname_with_scope();
    return FAILED;
  }
  *group_is_empty = false;
  mirror_op = CreateMirrorOps(mirror_group.name(), mirror_group.GetDevNum());
  mirror_ops_new->emplace_back(std::make_shared<OperatorVectorValue>(mirror_op));
  mirror_ops->emplace_back(mirror_op);
  return SUCCESS;
}

Status GroupedMatmulInfo::InferOperatorVectorListForShapeList(const TensorInfoBasePtr &tensor_info,
                                                              const int64_t &input_idx,
                                                              std::vector<OperatorVectorBasePtr> *mirror_ops_new,
                                                              bool *group_is_empty) {
  std::vector<RankList> repeated_rank_lists;
  for (size_t i = 0; i < tensor_info->size(); ++i) {
    auto info = tensor_info->GetElement(SizeToLong(i));
    if (info->is_list()) {
      MS_LOG(ERROR) << "For " << name_ << ": does not support tuple in tuple to infer mirror ops yet ";
      return FAILED;
    }
    auto tensor_info_value = info->GetValue();
    if (tensor_info_value == TensorInfo()) {
      MS_LOG(INFO) << "In tuple there is a TensorInfo(), break";
      repeated_rank_lists.clear();
      break;
    }
    repeated_rank_lists.push_back(tensor_info_value.tensor_layout().InferRepeatedGroup());
  }
  if (repeated_rank_lists.empty()) {
    std::vector<OperatorVectorBasePtr> op_vector_list(tensor_info->size(),
                                                      std::make_shared<OperatorVectorValue>(OperatorVector()));
    mirror_ops_new->emplace_back(std::make_shared<OperatorVectorList>(op_vector_list));
    return SUCCESS;
  }
  std::vector<OperatorVectorBasePtr> mirror_ops;
  for (const auto &repeated_rank_list : repeated_rank_lists) {
    OperatorVector mirror_op;
    if (repeated_rank_list.size() == 1) {
      MS_LOG(INFO) << name_ << ": The mirror group is empty, the input index is " << input_idx;
      mirror_ops.emplace_back(std::make_shared<OperatorVectorValue>(mirror_op));
      continue;
    }
    if (is_auto_parallel_) {
      if (g_device_manager->CheckDeviceList(repeated_rank_list) != SUCCESS) {
        MS_LOG(INFO) << name_ << ": Try to create communication group : " << repeated_rank_list
                     << " failed in auto parallel mode, "
                        "this error can be ignored in parallel strategies searching step";
        return FAILED;
      }
      return SUCCESS;
    }

    Group mirror_group;
    if (g_device_manager->CreateGroup(repeated_rank_list, &mirror_group) != SUCCESS) {
      MS_LOG(ERROR) << name_
                    << ": Create communication group by tensor_map failed, the rank_list is: " << repeated_rank_list
                    << ", the full_name of node is: " << cnode_->fullname_with_scope();
      return FAILED;
    }
    *group_is_empty = false;
    mirror_op = CreateMirrorOps(mirror_group.name(), mirror_group.GetDevNum());
    mirror_ops.push_back(std::make_shared<OperatorVectorValue>(mirror_op));
  }
  mirror_ops_new->emplace_back(std::make_shared<OperatorVectorList>(mirror_ops));
  return SUCCESS;
}

// 1.getattr
Status GroupedMatmulInfo::GetAttrs() {
  auto tensorlist_x_shape = inputs_shape_new_.at(kInputX);
  auto tensorlist_w_shape = inputs_shape_new_.at(kInputWeight);
  MS_EXCEPTION_IF_NULL(tensorlist_x_shape);
  MS_EXCEPTION_IF_NULL(tensorlist_w_shape);

  if (!tensorlist_x_shape->is_list() || !tensorlist_w_shape->is_list()) {
    MS_EXCEPTION(ValueError) << "For '" << name_ << "', the input x or input weight is not TensorList";
  }

  mat_x_dimension_ = tensorlist_x_shape->GetElement(0)->GetValue().size();  // get inputx[0] shape size
  mat_w_dimension_ = tensorlist_w_shape->GetElement(0)->GetValue().size();  // get weight[0] shape size
  if (!(mat_x_dimension_ >= gmmTensor2D && mat_x_dimension_ <= gmmTensor4D)) {
    MS_LOG(ERROR) << name_ << ": The dim of mat_x should be 2D ~ 3D Tensor , but the dim of mat_x is "
                  << mat_x_dimension_ << ", the dim of mat_w is " << mat_w_dimension_;
    return FAILED;
  }

  if (mat_x_dimension_ > gmmTensor3D || mat_w_dimension_ > gmmTensor3D) {
    MS_LOG(ERROR) << name_ << ": The dim of mat_x or mat_w can not smaller than 2, but the dim of mat_x is "
                  << mat_x_dimension_ << ", the dim of mat_w is " << mat_w_dimension_;
    return FAILED;
  }

  auto split_item_value = GetScalarValueFromInputsWithCheck<int64_t>(input_value_, name_, SPLIT_ITEM);
  if (!split_item_value.has_value()) {
    return FAILED;
  }
  split_item_ = split_item_value.value();

  auto group_type_value = GetScalarValueFromInputsWithCheck<int64_t>(input_value_, name_, GROUP_TYPE);
  if (!group_type_value.has_value()) {
    return FAILED;
  }
  group_type_ = group_type_value.value();

  return SUCCESS;
}

// 2.checkstra
Status GroupedMatmulInfo::CheckStrategy(const StrategyPtr &strategy) {
  NewStrategies stra = strategy->GetInputNewDim();
  auto mat_x_strategy = stra[0]->GetAllElements();
  auto mat_w_strategy = stra[1]->GetAllElements();

  for (size_t i = 0; i < mat_x_strategy.size(); i++) {
    size_t mat_x_size = mat_x_strategy[i].size();
    size_t mat_w_size = mat_w_strategy[i].size();
    if ((mat_x_size != mat_x_dimension_) || (mat_w_size != mat_w_dimension_)) {
      MS_LOG(ERROR) << name_ << ": The dimensions of mat_x or mat_w's strategy is wrong. "
                    << "The length of strategy should equal the length of input. Current input x dimension is "
                    << mat_x_dimension_ << " input x strategy is " << ShapeToString(mat_x_strategy[i])
                    << " Current input w dimension is " << mat_w_dimension_ << " input w strategy is "
                    << ShapeToString(mat_w_strategy[i]);
      return FAILED;
    }

    if (mat_x_strategy[i].back() != mat_w_strategy[i].at(SECOND_FROM_END(mat_w_size))) {
      // for example: mat_x_strategy[i]:[2,4,16], mat_w_strategy[i]:[8,16,32], [16] in the example
      MS_LOG(ERROR) << name_ << ": Invalid strategy for mat_x " << ShapeToString(mat_x_strategy[i]) << " and mat_w "
                    << ShapeToString(mat_w_strategy[i]) << ". The shard num of first input's column is "
                    << mat_x_strategy[i].back() << ", but the shard num of second input's row is "
                    << mat_w_strategy[i].at(SECOND_FROM_END(mat_w_size));
      return FAILED;
    }
  }
  return SUCCESS;
}

Status GroupedMatmulInfo::CheckInputLayout() {
  for (size_t i = 0; i < inputs_tensor_info_new_.size(); ++i) {
    auto input_info = inputs_tensor_info_new_.at(i)->GetAllElements();
    MS_LOG(WARNING) << "The input " << i << " layout is ";
    for (size_t j = 0; j < input_info.size(); ++j) {
      auto in_layout = input_info[j].tensor_layout();
      auto in_tensor_map_before = in_layout.tensor_map_before();
      MS_LOG(WARNING) << "The item " << j << ": " << in_tensor_map_before;
    }
  }
  // Check the number of input shape and input layout
  // if (inputs_tensor_info_new_.size() != inputs_shape_new_.size()) {
  //   MS_LOG(ERROR) << "The shape of " << name_ << " is " << inputs_shape_new_.size()
  //                 << ", which is not equal to the input tensor layout size " << inputs_tensor_info_new_.size();
  //   return FAILED;
  // }
  auto tensorlist_x_shape = inputs_shape_new_.at(kInputX);
  auto tensorlist_w_shape = inputs_shape_new_.at(kInputWeight);
  if (!inputs_tensor_info_new_.at(kInputX)->is_list() || !inputs_tensor_info_new_.at(kInputWeight)->is_list()) {
    MS_LOG(ERROR) << name_ << ": The input layout of mat_x or mat_w is not List";
    return FAILED;
  }
  auto x_info = inputs_tensor_info_new_.at(kInputX)->GetAllElements();
  auto w_info = inputs_tensor_info_new_.at(kInputWeight)->GetAllElements();

  for (size_t i = 0; i < x_info.size(); ++i) {
    auto x_in_layout = x_info[i].tensor_layout();
    auto w_in_layout = w_info[i].tensor_layout();
    auto x_in_tensor_map_before = x_in_layout.tensor_map_before();
    auto w_in_tensor_map_before = w_in_layout.tensor_map_before();
    if (x_in_tensor_map_before.size() != mat_x_dimension_ || w_in_tensor_map_before.size() != mat_w_dimension_) {
      MS_LOG(ERROR) << name_ << ": The dimensions of mat_x or mat_w's layout is wrong. "
                    << "The length of layout should equal the length of input. Current input x dimension is "
                    << mat_x_dimension_ << " input x layout is " << x_in_tensor_map_before
                    << " Current input w dimension is " << mat_w_dimension_ << " input w layout is "
                    << w_in_tensor_map_before;
      return FAILED;
    }
    if (x_in_layout.device_arrangement_origin().array() != w_in_layout.device_arrangement_origin().array()) {
      MS_LOG(ERROR) << "The device_matrix of input X " << x_in_layout.device_arrangement_origin().array()
                    << " dose not equal to device_matrix of input W "
                    << w_in_layout.device_arrangement_origin().array();
      return FAILED;
    }
    if (CheckNDTPInputLayout(x_in_layout, w_in_layout) == SUCCESS) {
      MS_LOG(INFO) << name_ << ": enable high dimension tensor parallel";
      continue;
    }
    if (x_in_tensor_map_before.back() != w_in_tensor_map_before.at(SECOND_FROM_END(w_in_tensor_map_before.size()))) {
      // for example: x_in_tensor_map_before:[2,1,0], x_in_tensor_map_before:[2,0,1], [0] in the example
      MS_LOG(ERROR) << name_ << ": The shard num of reduce_dim is not equal for mat_x " << x_in_tensor_map_before
                    << " and mat_w" << w_in_tensor_map_before;
      return FAILED;
    }
  }
  MS_LOG(INFO) << name_ << ": CheckInputLayout success.";

  return SUCCESS;
}

Status GroupedMatmulInfo::CheckNDTPInputLayout(const TensorLayout &x_in_layout, const TensorLayout &w_in_layout) {
  MS_LOG(INFO) << "CheckNDTPInputLayout";
  enable_nd_tp_ = false;
  auto a_tensor_map = x_in_layout.tensor_map_before();
  auto b_tensor_map = w_in_layout.tensor_map_before();
  size_t axis0_0 = x_in_layout.tensor_shape_before().array().size() - kIndex2;
  size_t axis0_1 = axis0_0 + kIndex1;

  size_t axis1_0 = w_in_layout.tensor_shape_before().array().size() - kIndex2;
  size_t axis1_1 = axis1_0 + kIndex1;
  MS_LOG(WARNING)<< "axis0_0" << axis0_0;
  MS_LOG(WARNING)<< "axis1_0" << axis1_0;
  MS_LOG(WARNING)<< "a_tensor_map" << a_tensor_map;
  MS_LOG(WARNING)<< "b_tensor_map" << b_tensor_map;

  // Currently, only support the 3D tensor parallel. 2D tensor parallel haven't got the positive result.
  // for 3D: (···, x)   （..., (x, z), y）
  if (a_tensor_map[axis0_1].size() == kSizeOne && b_tensor_map[axis1_0].size() == kSizeTwo &&
      b_tensor_map[axis1_1].size() == kSizeOne && a_tensor_map[axis0_1][kIndex0] == b_tensor_map[axis1_0][kIndex0]) {
    // Judge whether  meet these conditions for the 3D.
    enable_nd_tp_ = true;

    // check
    auto all_gather_axis_tensor_map = b_tensor_map[axis1_0];
    // (..., x), (..., (x, z), y) -> z should be all_gathered
    auto z_tensor_map_dim = all_gather_axis_tensor_map[all_gather_axis_tensor_map.size() - kIndex1];
    if (z_tensor_map_dim == -1) {
      return SUCCESS;
    }
    int64_t z_shard = w_in_layout.device_arrangement_origin().GetDimByReverseIdx(LongToUlong(z_tensor_map_dim));
    if (z_shard != MIN_SLICE_NUM) {
      MS_LOG(EXCEPTION) << name_ << ": need allgather z for NDTP.";
      ndtp_w_all_gather_axis_ = axis1_0;
    }
    return SUCCESS;
  }
  MS_LOG(INFO) << "not use ndtp layout.";
  return FAILED;
}

Status GroupedMatmulInfo::CheckOutputLayout() {
  // 流程上先outputs_tensor_info_new_赋值上用户输入的layout，
  // 如果outputs_tensor_info_new_的layout数量不等于输出数量，清空outputs_tensor_info_new_，用InferOutputTensorInfo赋值
  // 最后执行CheckOutputLayout
  MS_LOG(INFO) << "begin CheckOutputLayout.";
  if (outputs_tensor_info_new_.empty()) {
    MS_LOG(ERROR) << name_ << ": The outputs tensor info is empty.";
    return FAILED;
  }
  if (output_infer_tensor_layout_list_ != nullptr && output_infer_tensor_layout_list_->size() != 0) {
    // output_infer_tensor_layout_list_ not empty means the user defined output layout is invalid. Directly use the
    // output_infer_tensor_layout
    MS_LOG(INFO) << "Using output tensor layout infer by input tensor layout.";
    return SUCCESS;
  }
  MS_LOG(INFO) << "begin InferOutputLayout.";
  output_infer_tensor_layout_list_ = InferOutputLayout();
  // todo: 对比所有输出layout，而不只是第一个
  // output_infer_tensor_layout 是pointer
  MS_LOG(INFO) << "end InferOutputLayout.";

  auto output_infer_tensor_layout = output_infer_tensor_layout_list_->GetElement(0)->GetValue();
  auto out_layout = outputs_tensor_info_new_[0]->GetValue().tensor_layout();  // user configured output tensor layout
  MS_LOG(INFO) << "*output_infer_tensor_layout == out_layout.";
  
  if (*output_infer_tensor_layout == out_layout) {
    MS_LOG(INFO)
      << "output tensor layout infer by input tensor layout is same with user configured output tensor layout.";
    return SUCCESS;
  }

  // check the axis where the reduce_scatter is performed
  auto x_info = inputs_tensor_info_new_.at(kInputX)->GetAllElements();
  auto x_in_layout = x_info[kIndex0].tensor_layout();  // get inputx[0] layout
  MS_LOG(INFO) << "x_in_layout."<<x_in_layout.ToString();

  

  size_t axis0 = x_in_layout.tensor_shape_before().array().size() - 1;

  auto axis_tensor_map = x_in_layout.tensor_map_before()[axis0];

  int64_t match_axis = -1;
  std::vector<std::vector<Shape>> reduce_scatter_out_tensor_map_list;
  TensorLayout reduce_scatter_out_layout;
  MS_LOG(INFO) << "size_t i = 0; i < output_infer_tensor_layout->tensor_map_before().size(); ++i)";

  for (size_t i = 0; i < output_infer_tensor_layout->tensor_map_before().size(); ++i) {
    // todo:深拷贝
    std::vector<Shape> output_extended_tensor_map = output_infer_tensor_layout->tensor_map_before();
    (void)output_extended_tensor_map[i].insert(output_extended_tensor_map[i].end(), axis_tensor_map.begin(), axis_tensor_map.end());    
    reduce_scatter_out_layout.InitFromExtendVector(output_infer_tensor_layout->device_arrangement_origin().array(),
                                                   output_extended_tensor_map,
                                                   output_infer_tensor_layout->tensor_shape_before().array());
    if (reduce_scatter_out_layout == out_layout) {
      match_axis = SizeToLong(i);
    }
    reduce_scatter_out_tensor_map_list.emplace_back(reduce_scatter_out_layout.tensor_map_before());
  }
  MS_LOG(INFO) << "end size_t i = 0; i < output_infer_tensor_layout->tensor_map_before().size(); ++i)";

  if (match_axis == -1) {
    MS_LOG(ERROR) << "The user configured output layout { device_matrix:"
                  << out_layout.device_arrangement_origin().array() << ", tensor_map:" << out_layout.tensor_map_before()
                  << ", tensor_shape:" << out_layout.tensor_shape_before().array()
                  << " } dose not match the inferred output layout { device_matrix:"
                  << output_infer_tensor_layout->device_arrangement_origin().array()
                  << ", tensor_map:" << output_infer_tensor_layout->tensor_map_before()
                  << ", tensor_shape:" << output_infer_tensor_layout->tensor_shape_before().array()
                  << " } (using all_reduce) or { device_matrix:"
                  << reduce_scatter_out_layout.device_arrangement_origin().array()
                  << ", tensor_map (can be one of the following):" << reduce_scatter_out_tensor_map_list
                  << ", tensor_shape:" << reduce_scatter_out_layout.tensor_shape_before().array()
                  << " } (using reduce_scatter)";
    return FAILED;
  }

  // check the shard number of the reduce axis, if it is not 1, then reducescatter is required
  int64_t axis_shard = 1;
  std::vector<int64_t> r_dim_vector;
  for (const auto &dim : axis_tensor_map) {
    if (dim == -1) {
      continue;
    }
    int64_t divisor = x_in_layout.device_arrangement_origin().GetDimByReverseIdx(LongToUlong(dim));
    axis_shard *= divisor;
    auto r_dim = SizeToLong(x_in_layout.device_arrangement_origin().array().size() - 1) - dim;
    r_dim_vector.push_back(r_dim);
  }
  // Relevant dimension is not split and all reduce is not required,
  if (axis_shard == MIN_SLICE_NUM) {
    MS_LOG(INFO) << name_
                 << ": Forward reduce scatter communication is not required because the ruduce axis is not splitted.";
    return SUCCESS;
  }

  forward_reduce_scatter_axis_ = match_axis;
  MS_LOG(INFO) << name_ << ": Forward reduce scatter communication is required. The reduce scatter axis is "
               << forward_reduce_scatter_axis_;
  return SUCCESS;
}

TensorLayoutBasePtr GroupedMatmulInfo::InferOutputLayout() {
  auto x_info = inputs_tensor_info_new_.at(kInputX)->GetAllElements();
  auto w_info = inputs_tensor_info_new_.at(kInputWeight)->GetAllElements();
  auto tensorlist_x_shape = inputs_shape_new_.at(kInputX);
  auto tensorlist_w_shape = inputs_shape_new_.at(kInputWeight);
  // use the first tensor layout of x and w to infer output tensor layout
  // test
  auto tensorlist_y_shape = outputs_shape_new_.at(kOutputY);
  MS_LOG(ERROR) << name_ << "X_shape GetAllElements: " << tensorlist_x_shape->GetAllElements();
  MS_LOG(ERROR) << name_ << "W_shape GetAllElements: " << tensorlist_w_shape->GetAllElements();
  MS_LOG(ERROR) << name_ << "y_shape GetAllElements: " << tensorlist_y_shape->GetAllElements();
  std::vector<TensorLayoutBasePtr> output_tensor_layout_value_list;
  for (size_t i = 0; i < outputs_shape_new_.size(); i++) {
    auto mat_x_shape = tensorlist_x_shape->GetElement(i)->GetValue();  // get inputx[i] shape
    auto mat_w_shape = tensorlist_w_shape->GetElement(i)->GetValue();  // get weight[i] shape
    auto x_in_layout = x_info[i].tensor_layout();                      // get inputx[i] layout
    auto w_in_layout = w_info[i].tensor_layout();                      // get weight[i] layout

    size_t axis0 = x_in_layout.tensor_shape_before().array().size() - 1;
    std::vector<Shape> output_extended_tensor_map;
    Shape output_tensor_shape;

    for (size_t i = 0; i < x_in_layout.tensor_shape_before().array().size(); ++i) {
      auto map_dim = x_in_layout.tensor_map_before()[i];
      auto shp_dim = x_in_layout.tensor_shape_before().array()[i];
      if (i != axis0) {
        output_extended_tensor_map.push_back(map_dim);
        output_tensor_shape.push_back(shp_dim);
      }
    }
    output_extended_tensor_map.push_back(w_in_layout.tensor_map_before()[mat_w_shape.size() - kDim1]);
    output_tensor_shape.push_back(w_in_layout.tensor_shape_before().GetDimByIdx(mat_w_shape.size() - kDim1));

    auto output_tensor_layout = std::make_shared<TensorLayout>();
    output_tensor_layout->InitFromExtendVector(x_in_layout.device_arrangement_origin().array(),
                                               output_extended_tensor_map, output_tensor_shape);
    TensorLayoutBasePtr out_tensor_layout = std::make_shared<TensorLayoutValue>(output_tensor_layout);
    output_tensor_layout_value_list.push_back(out_tensor_layout);
  }
  // TensorLayoutBasePtr out_tensor_layout = std::make_shared<TensorLayoutList>(output_tensor_layout_value_list);

  return std::make_shared<TensorLayoutList>(output_tensor_layout_value_list);
}

Status GroupedMatmulInfo::InferOutputTensorInfo() {
  output_infer_tensor_layout_list_ = InferOutputLayout();
  // TODO: the tensor_map_before of infer output tensor layout may be wrong when multi output
  // TensorInfoBasePtr output_tensor_info_list=std::make_shared<TensorInfoList>(output_infer_tensor_layout_list_);
  // copy the output tensor info to all output tensor
  for (size_t i = 0; i < outputs_shape_new_.size(); i++) {
    outputs_tensor_info_new_.emplace_back(
      std::make_shared<TensorInfoValue>(output_infer_tensor_layout_list_->GetElement(i)));
  }

  return SUCCESS;
}

// 3.devmatrix
Status GroupedMatmulInfo::InferDevMatrixShape() {
  NewStrategies stra = strategy_->GetInputNewDim();
  auto mat_x_strategy = (stra.at(0)->GetAllElements())[0];
  auto mat_w_strategy = (stra.at(1)->GetAllElements())[0];

  Shape common_shape;
  size_t mat_x_size = mat_x_strategy.size();
  size_t mat_w_size = mat_w_strategy.size();

  // mat_x_strategy: [bs, N,  h] or [N, h]
  // mat_b_strategy: [E,  h, 4h] or [h, 4h]
  // cur dev_matrix_shape: [bs, N] or [N],  only use mat_x_stra
  for (size_t i = 0; i < mat_x_size - 1; i++) {
    common_shape.push_back(mat_x_strategy.at(i));  // [2] in the example
  }

  // mat_x_strategy: [bs, N, h] or [N, h]   x   mat_b_strategy: [E, h, 4h] or [h, 4h]
  // cur dev_matrix_shape: [bs, N, h, 4h] or [N, h, 4h]
  common_shape.push_back(mat_w_strategy.at(SECOND_FROM_END(mat_w_size)));
  common_shape.push_back(mat_w_strategy.back());

  dev_matrix_shape_ = common_shape;
  origin_dev_matrix_shape_ = dev_matrix_shape_;
  MS_LOG(INFO) << name_ << ": The dev matrix shape is " << dev_matrix_shape_;
  return SUCCESS;
}

void GroupedMatmulInfo::SetOptionalInputTensorMap(const size_t &index, size_t *valid_input_index) {
  MS_EXCEPTION_IF_NULL(valid_input_index);
  if (input_value_[index] != nullptr && !input_value_[index]->isa<None>()) {
    MS_EXCEPTION_IF_NULL(inputs_shape_new_[*valid_input_index]);
    auto input_shape = inputs_shape_new_[*valid_input_index]->GetElement(0);
    Shape nosplit_tensor_map_idx;
    if (input_shape->size() == 1) {
      nosplit_tensor_map_idx.emplace_back(0);  // {0}
    } else if (input_shape->size() == gmmTensor2D) {
      nosplit_tensor_map_idx.emplace_back(-1);
      nosplit_tensor_map_idx.emplace_back(0);  // {-1, 0}
    } else {
      MS_EXCEPTION(ShapeError) << "op [" << name_
                               << " ] set infer tensor map error. Current input_value_ size: " << input_value_.size()
                               << ", inputs_shape_new_ size: " << inputs_shape_new_.size()
                               << ". Current input_value_ idx is: " << index
                               << ", inputs_shape_new_ index is: " << *valid_input_index << ". inputs_shape_new_ ["
                               << *valid_input_index << "] size is: " << input_shape->size();
    }
    std::vector<ShapeBasePtr> nosplit_tensorlist_map_idx;
    for (size_t i = 0; i < inputs_shape_new_[*valid_input_index]->size(); i++) {
      nosplit_tensorlist_map_idx.emplace_back(std::make_shared<ShapeValue>(nosplit_tensor_map_idx));
    }
    inputs_tensor_map_new_.emplace_back(std::make_shared<ShapeList>(nosplit_tensorlist_map_idx));
    (*valid_input_index)++;
  }
}

// 4.TensorMap
Status GroupedMatmulInfo::InferTensorMap() {
  // need to use origin_dev_matrix_shape_ here, since the dev_matrix_shape_ will be changed if repeated calculation.
  // origin_dev_matrix_shape_: [bs, N, h, 4h] or [N, h, 4h]
  //                            3   2  1   0      2  1  0
  auto size = origin_dev_matrix_shape_.size();

  // x: [bs, N, h] or [N, h] --> {3, 2, 1} or {2, 1}
  Shape x_tensor_map_idx;
  for (size_t i = size - 1; i >= 1; i--) {
    x_tensor_map_idx.emplace_back(i);
  }
  std::vector<ShapeBasePtr> x_tensorist_map_idx;
  for (size_t i = 0; i < inputs_shape_new_[kInputX]->size(); i++) {
    x_tensorist_map_idx.emplace_back(std::make_shared<ShapeValue>(x_tensor_map_idx));
  }
  inputs_tensor_map_new_.emplace_back(std::make_shared<ShapeList>(x_tensorist_map_idx));

  // weight: [h, 4h] --> {1, 0} [E, h, 4h] --> {-1, 1, 0}
  Shape weight_tensor_map_idx;
  if (inputs_shape_new_[kInputWeight]->GetElement(0)->size() == gmmTensor3D) {
    weight_tensor_map_idx.emplace_back(-1);
  }
  weight_tensor_map_idx.emplace_back(1);
  weight_tensor_map_idx.emplace_back(0);
  std::vector<ShapeBasePtr> weight_tensorlist_map_idx;
  for (size_t i = 0; i < inputs_shape_new_[kInputWeight]->size(); i++) {
    weight_tensorlist_map_idx.emplace_back(std::make_shared<ShapeValue>(weight_tensor_map_idx));
  }
  inputs_tensor_map_new_.emplace_back(std::make_shared<ShapeList>(weight_tensorlist_map_idx));

  // bias: [4h] --> {0} / [E, 4h] --> {-1, 0} / not emplace_back shape when b is None
  if (!input_value_[kInputBias]->isa<None>()) {
    Shape bias_tensor_map_idx;
    if (inputs_shape_new_[kInputBias]->GetElement(0)->size() == gmmTensor2D) {
      bias_tensor_map_idx.emplace_back(-1);
    }
    bias_tensor_map_idx.emplace_back(0);
    std::vector<ShapeBasePtr> bias_tensorlist_map_idx;
    for (size_t i = 0; i < inputs_shape_new_[kInputBias]->size(); i++) {
      bias_tensorlist_map_idx.emplace_back(std::make_shared<ShapeValue>(bias_tensor_map_idx));
    }
    inputs_tensor_map_new_.emplace_back(std::make_shared<ShapeList>(bias_tensorlist_map_idx));
  }

  size_t valid_input_index = kInputScale;

  SetOptionalInputTensorMap(kInputScale, &valid_input_index);
  SetOptionalInputTensorMap(kInputOffset, &valid_input_index);
  SetOptionalInputTensorMap(kInputAntiquantScale, &valid_input_index);
  SetOptionalInputTensorMap(kInputAntiquantOffset, &valid_input_index);

  // optional grouplist
  Shape grouplist_tensor_map_idx;
  if (input_value_[kInputGroupList] != nullptr && input_value_[kInputGroupList]->isa<None>()) {
    grouplist_tensor_map_idx.emplace_back(-1);
  } else {
    grouplist_tensor_map_idx.emplace_back(grouplist_dp_idx);
  }

  inputs_tensor_map_new_.emplace_back(std::make_shared<ShapeValue>(grouplist_tensor_map_idx));

  // origin_dev_matrix_shape_: [bs, N, h, 4h] or [N, h, 4h]
  // out: [bs, N, 4h] or [N, 4h] --> {3, 2} or {2}
  Shape out_tensor_map_idx;
  for (size_t i = size - 1; i > 1; i--) {
    out_tensor_map_idx.emplace_back(i);
  }
  // out: [bs, N, 4h] or [N, 4h] --> {3, 2, 0} or {2, 0}
  out_tensor_map_idx.emplace_back(0);

  // split all output
  for (size_t i = 0; i < outputs_shape_new_.size(); i++) {
    outputs_tensor_map_new_.emplace_back(std::make_shared<ShapeValue>(out_tensor_map_idx));
  }

  return SUCCESS;
}

Status GroupedMatmulInfo::InferAsLossDivisor() {
  if (!ParallelContext::GetInstance()->loss_repeated_mean()) {
    as_loss_divisor_ = 1;
    return SUCCESS;
  }

  if (outputs_tensor_map_new_.empty()) {
    MS_LOG(ERROR) << name_ << ": The outputs tensor map is empty.";
    return FAILED;
  }

  if (outputs_tensor_map_new_[0]->empty()) {
    as_loss_divisor_ = stage_device_size_;
    MS_LOG(INFO) << name_ << ": The output is a scalar, use the dev size " << as_loss_divisor_ << ", loss divisor.";
    return SUCCESS;
  }

  if (out_dev_matrix_shape_.empty()) {
    out_dev_matrix_shape_ = dev_matrix_shape_;
  }
  as_loss_divisor_ =
    ComputeRepeatDeviceNumByTensorMap(out_dev_matrix_shape_, outputs_tensor_map_new_[0]->GetAllElements()[0]);
  MS_LOG(INFO) << name_ << ": the dev matrix shape is " << ShapeToString(out_dev_matrix_shape_)
               << ", the output tensor map is " << ShapeToString(outputs_tensor_map_new_[0]->GetAllElements()[0])
               << ", loss divisor is " << as_loss_divisor_;
  return SUCCESS;
}

Status GroupedMatmulInfo::InferAsLossDivisorByLayout() {
  if (!ParallelContext::GetInstance()->loss_repeated_mean()) {
    as_loss_divisor_ = 1;
    return SUCCESS;
  }

  if (outputs_tensor_info_new_.empty()) {
    MS_LOG(ERROR) << name_ << ": The outputs tensor info is empty.";
    return FAILED;
  }

  TensorMaps outputs_tensor_map = outputs_tensor_info_new_[0]->GetValue().tensor_layout().tensor_map_before();
  if (outputs_tensor_map.empty()) {
    MS_LOG(INFO) << name_ << ": out_dev_matrix_shape is empty";
    as_loss_divisor_ = stage_device_size_;
    MS_LOG(INFO) << name_ << ": The output is a scalar, use the dev size " << as_loss_divisor_ << ", loss divisor.";
    return SUCCESS;
  }

  auto out_dev_matrix_shape =
    outputs_tensor_info_new_[0]->GetValue().tensor_layout().device_arrangement_origin().array();
  if (out_dev_matrix_shape.empty()) {
    out_dev_matrix_shape = dev_matrix_shape_;
  }
  Shape squashed_tensor_map;
  for (const auto &tensor_map : outputs_tensor_map) {
    std::copy(tensor_map.begin(), tensor_map.end(), std::back_inserter(squashed_tensor_map));
  }
  as_loss_divisor_ = ComputeRepeatDeviceNumByTensorMap(out_dev_matrix_shape, squashed_tensor_map);
  MS_LOG(INFO) << name_ << ": the dev matrix shape is " << ShapeToString(out_dev_matrix_shape)
               << ", the output tensor map is " << ShapeToString(squashed_tensor_map) << ", loss divisor is "
               << as_loss_divisor_;
  return SUCCESS;
}

Status GroupedMatmulInfo::InferForwardCommunication() {
  if (is_layout_config_) {
    return SUCCESS;
  }

  forward_op_.clear();

  size_t dimension = origin_dev_matrix_shape_.size();
  size_t relevant_dimension_index = SECOND_FROM_END(dimension);
  // Get N axis
  // Relevant dimension is not split and all reduce is not required,
  // need to use origin_dev_matrix_shape_ here, since the dev_matrix_shape_ will be changed if repeated calculation.
  if (origin_dev_matrix_shape_.at(relevant_dimension_index) == MIN_SLICE_NUM) {
    MS_LOG(INFO) << name_ << ": Forward all reduce is not required.";
    return SUCCESS;
  }

  if (repeated_calc_num_ > 1 && !repeated_num_in_dev_matrix_right_) {
    // if repeated calculation and repeated num in the left of dev matrix, the index of relevant dimension should add 1
    relevant_dimension_index += 1;
  }

  std::vector<Group> group_list;
  if (CreateGroupByDim(relevant_dimension_index, &group_list) != SUCCESS) {
    ReportError(name_ + ": Infer forward communication, create group failed.");
    return FAILED;
  } else if (group_list.empty() || group_list.front().GetDevNum() <= kSizeOne) {
    MS_LOG(INFO) << name_ << ": Forward all reduce is not required.";
    return SUCCESS;
  }

  MS_LOG(INFO) << name_ << ": Need push_back op num: " << outputs_shape_new_.size();
  for (size_t i = 0; i < outputs_shape_new_.size(); i++) {
    Operator op;
    op = CreateAllReduceOp(REDUCE_OP_SUM, group_list[0].name());
    forward_op_.push_back(op);
  }

  MS_LOG(INFO) << name_ << ": The group name of forward communication is " << group_list[0].name();
  return SUCCESS;
}

Status GroupedMatmulInfo::InferForwardCommunicationByLayout() {
  if ((enable_nd_tp_ && ndtp_w_all_gather_axis_ != -1) || forward_reduce_scatter_axis_ != -1) {
    // ReduceScatter in different dim should be supported, but forward_op_ only supports first dim.
    // So when forward_op_ is ReduceScatter, it will be inserted by replace_graph.
    return SUCCESS;
  }
  forward_op_.clear();
  forward_op_interleaved_.clear();

  auto x_info = inputs_tensor_info_new_.at(kInputX)->GetAllElements();
  auto x_in_layout = x_info[kIndex0].tensor_layout();  // get inputx[0] layout

  size_t axis0 = x_in_layout.tensor_shape_before().array().size() - 1;
  auto axis_tensor_map = x_in_layout.tensor_map_before()[axis0];
  int64_t axis_shard = 1;
  std::vector<int64_t> r_dim_vector;
  for (const auto &dim : axis_tensor_map) {
    if (dim == -1) {
      continue;
    }
    int64_t divisor = x_in_layout.device_arrangement_origin().GetDimByReverseIdx(LongToUlong(dim));
    axis_shard *= divisor;
    auto r_dim = SizeToLong(x_in_layout.device_arrangement_origin().array().size() - 1) - dim;
    r_dim_vector.push_back(r_dim);
  }
  // Relevant dimension is not split and all reduce is not required,
  if (axis_shard == MIN_SLICE_NUM) {
    MS_LOG(INFO) << name_ << ": Forward communication is not required.";
    return SUCCESS;
  }
  RankList repeated_rank_list;
  auto device_matrix = DeviceMatrix(g_device_manager->global_rank(), g_device_manager->GetDeviceListInThisStage(),
                                    x_in_layout.device_arrangement_origin().array());
  if (device_matrix.GetDevicesAlongMultiDim(r_dim_vector, &repeated_rank_list) != SUCCESS) {
    MS_LOG(ERROR) << name_ << ": Infer Forward communication by multi axis failed.";
    return FAILED;
  }
  if (repeated_rank_list.size() == 1) {
    MS_LOG(INFO) << name_ << ": Forward communication is not required.";
    return SUCCESS;
  }

  Group forward_group;
  if (g_device_manager->CreateGroup(repeated_rank_list, &forward_group) != SUCCESS) {
    MS_LOG(ERROR) << name_
                  << ": Create communication group by tensor_map failed, the rank_list is: " << repeated_rank_list
                  << ", the full_name of node is: " << cnode_->fullname_with_scope();
    return FAILED;
  }

  MS_LOG(INFO) << name_ << ": Need push_back op num: " << outputs_shape_new_.size();
  for (size_t i = 0; i < outputs_shape_new_.size(); i++) {
    Operator op;
    op = CreateAllReduceOp(REDUCE_OP_SUM, forward_group.name());
    forward_op_.push_back(op);
  }

  MS_LOG(INFO) << name_ << ": The group name of forward communication is " << forward_group.name();
  return SUCCESS;
}

void GroupedMatmulInfo::SetCommOpAttrs(AnfNodePtr *comm_op, const AnfNodePtr &matmul) {
  auto comm_cnode = (*comm_op)->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(comm_cnode);
  comm_cnode->AddPrimalAttr(kPrimalAttrForwardCommNodeUniqueId, MakeValue<std::string>(matmul->UniqueId()));
  auto comm_prim = GetCNodePrimitive(comm_cnode);
  auto instance_name = comm_prim->instance_name();
  comm_prim->set_instance_name(FORWARD_OP + instance_name);
}

void GroupedMatmulInfo::SetReplaceOpCommRecompute(AnfNodePtr *replace_op, const CNodePtr &cnode) {
  // add recompute_comm_op attrs
  auto prim_origin = GetCNodePrimitive(cnode);
  auto replace_op_prim = GetCNodePrimitive(*replace_op);
  if (prim_origin != nullptr && prim_origin->HasAttr(RECOMPUTE_COMM_OP)) {
    auto origin_recompute_op_attr = prim_origin->GetAttr(RECOMPUTE_COMM_OP);
    replace_op_prim->AddAttr(RECOMPUTE_COMM_OP, origin_recompute_op_attr);
  } else if (prim_origin != nullptr && prim_origin->HasAttr(RECOMPUTE)) {
    replace_op_prim->AddAttr(RECOMPUTE_COMM_OP, prim_origin->GetAttr(RECOMPUTE));
  }
}

void GroupedMatmulInfo::SetMatMulReplaceCommInputRecompute(AnfNodePtr *replace_comm_input_op, const CNodePtr &cnode) {
  // add recompute attrs
  auto prim_origin = GetCNodePrimitive(cnode);
  auto replace_op_prim = GetCNodePrimitive(*replace_comm_input_op);
  if (prim_origin != nullptr && prim_origin->HasAttr(RECOMPUTE_COMM_OP)) {
    replace_op_prim->AddAttr(RECOMPUTE, prim_origin->GetAttr(RECOMPUTE_COMM_OP));
  }
}

AnfNodePtr GroupedMatmulInfo::GetInputOutputNodeForNDTP(const CNodePtr &cnode,
                                                        const AnfNodePtr &matmul_actual_input_node,
                                                        GenerateGraph *gen_g,
                                                        std::vector<std::pair<AnfNodePtr, int64_t>> *input_nodes) {
  // 1. support insert all gather for weight in high dimension tensor parallel when enable_nd_tp_ = true and
  // ndtp_w_all_gather_axis_ != -1
  // 2. support insert forward reducescatter in any axis of the output when forward_reduce_scatter_axis_ != -1
  // matmul_actual_input_node: reserved for the interleave.
  MS_LOG(INFO) << name_ << "Start to create the NDTP replace graph.";
  auto x_info = inputs_tensor_info_new_.at(kInputX)->GetAllElements();
  auto w_info = inputs_tensor_info_new_.at(kInputWeight)->GetAllElements();
  auto x_in_layout = x_info[kIndex0].tensor_layout();  // get inputx[0] layout
  auto w_in_layout = w_info[kIndex0].tensor_layout();  // get inputw[0] layout

  // 1. input x
  AnfNodePtr input_x;
  if (matmul_actual_input_node == nullptr) {
    input_x = gen_g->virtual_input_node();
  } else {
    input_x = matmul_actual_input_node;
  }

  // 2. input w
  AnfNodePtr input_w;
  if (!enable_nd_tp_ || ndtp_w_all_gather_axis_ == -1) {
    input_w = gen_g->virtual_input_node();
  } else {
    auto all_gather_axis_tensor_map = w_in_layout.tensor_map_before()[ndtp_w_all_gather_axis_];
    // (..., x), (..., (x, z), y) -> z should be all_gathered
    auto z_tensor_map_dim = all_gather_axis_tensor_map[all_gather_axis_tensor_map.size() - kIndex1];
    if (z_tensor_map_dim == -1) {
      MS_LOG(EXCEPTION) << name_ << ": Insert ndtp weight allgather communication op failed for z_tensor_map_dim = -1.";
    }
    int64_t z_shard = w_in_layout.device_arrangement_origin().GetDimByReverseIdx(LongToUlong(z_tensor_map_dim));
    if (z_shard == MIN_SLICE_NUM) {
      MS_LOG(EXCEPTION) << name_ << ": Insert ndtp weight allgather communication op failed for z_shard = 1.";
    }
    // input (weight) all gather device dim.
    auto reverse_z_dim =
      SizeToLong(w_in_layout.device_arrangement_origin().array().size() - kIndex1) - z_tensor_map_dim;
    auto device_matrix = DeviceMatrix(g_device_manager->global_rank(), g_device_manager->GetDeviceListInThisStage(),
                                      w_in_layout.device_arrangement_origin().array());
    std::vector<Group> z_group_list;  // 3D TP z dimension communication group
    if (CreateGroupByDimWithDevMatrix(&device_matrix, reverse_z_dim, &z_group_list) != SUCCESS) {
      MS_LOG_WITH_NODE(EXCEPTION, cnode) << name_ << "Create group failed";
    }
    if (z_group_list.empty()) {
      MS_LOG(EXCEPTION) << name_ << ": Insert ndtp weight allgather communication op failed for z comm group is empty.";
    }

    std::vector<AnfNodePtr> make_tuple_inputs;
    make_tuple_inputs.push_back(NewValueNode(prim::kPrimMakeTuple));
    for (size_t i = 0; i < inputs_shape_new_.at(kInputWeight)->size(); i++) {
      // tuple get item
      auto tuple_get_item =
        gen_g->PushBack({gen_g->NewOpInst(TUPLE_GETITEM), gen_g->virtual_input_node(), CreatInt64Imm(i)});
      input_nodes->push_back(std::make_pair(tuple_get_item, kIndex2));  // get_item from tuple of input w
      SetMatMulReplaceCommInputRecompute(&tuple_get_item, cnode);

      OperatorAttrs all_gather_attrs;
      Attr attr_group = std::make_pair(GROUP, MakeValue(z_group_list[kIndex0].name()));
      all_gather_attrs.push_back(attr_group);
      auto z_all_gather = gen_g->PushBack({gen_g->NewOpInst(ALL_GATHER, all_gather_attrs), tuple_get_item});
      // SetCommOpAttrs(&z_all_gather, matmul);
      SetMatMulReplaceCommInputRecompute(&z_all_gather, cnode);
      auto z_all_gather_output =
        this->ComputePreAllGatherGraph(cnode, gen_g, z_group_list, reverse_z_dim, z_all_gather);
      MS_EXCEPTION_IF_NULL(z_all_gather_output);
      make_tuple_inputs.push_back(z_all_gather_output);
    }
    auto make_tuple = gen_g->PushBack(make_tuple_inputs);
    SetMatMulReplaceCommInputRecompute(&make_tuple, cnode);
    input_w = make_tuple;
  }

  // 3. grouped matmul
  OperatorAttrs op_attrs = {std::make_pair(SPLIT_ITEM, MakeValue(split_item_)),
                            std::make_pair(GROUP_TYPE, MakeValue(group_type_))};
  auto matmul =
    gen_g->PushBack({gen_g->NewOpInst(GROUPED_MATMUL, op_attrs), input_x, input_w, gen_g->virtual_input_node(),
                     gen_g->virtual_input_node(), gen_g->virtual_input_node(), gen_g->virtual_input_node(),
                     gen_g->virtual_input_node(), gen_g->virtual_input_node()});
  SetReplaceOpCommRecompute(&matmul, cnode);

  // 4.set input nodes index
  if (matmul_actual_input_node == nullptr) {
    input_nodes->push_back(std::make_pair(matmul, kIndex1));
  }
  if (!enable_nd_tp_ || ndtp_w_all_gather_axis_ == -1) {
    input_nodes->push_back(std::make_pair(matmul, kIndex2));
  }
  for (size_t index = 3; index <= kInputGroupList + 1; index++) {
    input_nodes->push_back(std::make_pair(matmul, index));
  }

  // 5.forward reduce scatter
  if (forward_reduce_scatter_axis_ == -1) {
    MS_LOG(INFO) << name_ << "No need forward reduce scatter, end to create the NDTP replace graph.";
    return matmul;
  }
  std::vector<AnfNodePtr> make_tuple_inputs;
  make_tuple_inputs.push_back(NewValueNode(prim::kPrimMakeTuple));
  for (size_t i = 0; i < outputs_shape_new_.size(); i++) {
    // tuple get item
    auto tuple_get_item = gen_g->PushBack({gen_g->NewOpInst(TUPLE_GETITEM), matmul, CreatInt64Imm(i)});
    SetMatMulReplaceCommInputRecompute(&tuple_get_item, cnode);
    AnfNodePtr reduce_scatter_op =
      this->ComputeForwardReduceScatterGraph(gen_g, tuple_get_item, x_in_layout, forward_reduce_scatter_axis_);
    MS_EXCEPTION_IF_NULL(reduce_scatter_op);
    make_tuple_inputs.push_back(reduce_scatter_op);
  }
  MS_LOG(INFO) << name_ << "End to create the NDTP replace graph.";
  auto make_tuple = gen_g->PushBack(make_tuple_inputs);
  SetMatMulReplaceCommInputRecompute(&make_tuple, cnode);
  return make_tuple;
}

AnfNodePtr GroupedMatmulInfo::ComputePreAllGatherGraph(const CNodePtr &cnode, GenerateGraph *gen_g,
                                                       const std::vector<Group> &device_group_list,
                                                       int64_t all_gather_tensor_axis,
                                                       const AnfNodePtr &all_gather_node) {
  // The gather dim of the All Gather ops is 0 by default, but we need it to gather in the `all_gather_tensor_axis`,
  // so the tensor should be split in the 0 dim and concat to the  `all_gather_tensor_axis` dim
  if (all_gather_tensor_axis != kIndex0) {
    size_t split_count = device_group_list[0].GetDevicesList().size();
    int64_t split_axis = kIndex0;
    Attr split_axis_attr = std::make_pair(AXIS, MakeValue(split_axis));
    Attr split_count_attr = std::make_pair(OUTPUT_NUM, MakeValue(SizeToLong(split_count)));
    OperatorAttrs split_attrs = {split_axis_attr, split_count_attr};
    auto split = gen_g->PushBack({gen_g->NewOpInst(SPLIT, split_attrs), all_gather_node});
    SetMatMulReplaceCommInputRecompute(&split, cnode);
    // tuple get item
    std::vector<AnfNodePtr> make_tuple_inputs;
    make_tuple_inputs.push_back(NewValueNode(prim::kPrimMakeTuple));
    for (int64_t i = 0; i < SizeToLong(split_count); ++i) {
      auto tuple_get_item = gen_g->PushBack({gen_g->NewOpInst(TUPLE_GETITEM), split, CreatInt64Imm(i)});
      SetMatMulReplaceCommInputRecompute(&tuple_get_item, cnode);
      make_tuple_inputs.push_back(tuple_get_item);
    }
    // make tuple
    auto make_tuple = gen_g->PushBack(make_tuple_inputs);
    SetMatMulReplaceCommInputRecompute(&make_tuple, cnode);
    // concat
    int64_t concat_axis = all_gather_tensor_axis;  // concat_axis is the index of the tensor, not the dev_matrix.
    auto concat = gen_g->PushBack({gen_g->NewOpInst(CONCAT), make_tuple, CreatInt64Imm(concat_axis)});
    SetMatMulReplaceCommInputRecompute(&concat, cnode);
    return concat;
  } else {
    return all_gather_node;
  }
}

AnfNodePtr GroupedMatmulInfo::ComputeForwardReduceScatterGraph(GenerateGraph *gen_g, const AnfNodePtr &matmul,
                                                               const TensorLayout &input_layout,
                                                               int64_t scatter_tensor_axis) {
  // 注意scatter 多个轴时的数据排布问题
  size_t axis0 = input_layout.tensor_shape_before().array().size() - 1;
  auto axis_tensor_map = input_layout.tensor_map_before()[axis0];
  int64_t axis_shard = 1;
  std::vector<int64_t> r_dim_vector;
  for (const auto &dim : axis_tensor_map) {
    if (dim == -1) {
      continue;
    }
    int64_t divisor = input_layout.device_arrangement_origin().GetDimByReverseIdx(LongToUlong(dim));
    axis_shard *= divisor;
    auto r_dim = SizeToLong(input_layout.device_arrangement_origin().array().size() - 1) - dim;
    r_dim_vector.push_back(r_dim);
  }
  // Relevant dimension is not split and reduce scatter is not required,
  if (axis_shard == MIN_SLICE_NUM) {
    MS_LOG(INFO) << name_ << ": Forward communication is not required.";
    return nullptr;
  }

  auto device_matrix = DeviceMatrix(g_device_manager->global_rank(), g_device_manager->GetDeviceListInThisStage(),
                                    input_layout.device_arrangement_origin().array());
  std::vector<Group> reduce_scatter_group_list;
  if (CreateGroupByMultiDimWithDevMatrix(&device_matrix, r_dim_vector, &reduce_scatter_group_list) != SUCCESS) {
    MS_LOG(EXCEPTION) << name_ << "Create group failed";
  }
  if (reduce_scatter_group_list.empty()) {
    MS_LOG(INFO) << name_ << ": Forward communication is not required.";
    return nullptr;
  }
  AnfNodePtr reduce_scatter_op;
  Attr attr_op = std::make_pair(OP, MakeValue(REDUCE_OP_SUM));
  Attr attr_group = std::make_pair(GROUP, MakeValue(reduce_scatter_group_list[kIndex0].name()));
  OperatorAttrs attrs = {attr_op, attr_group};
  if (scatter_tensor_axis != kIndex0) {
    // transpose the 0th dim and the wanted scatter dim of the tensor.
    size_t tensor_array_size_before = input_layout.tensor_shape_before().array().size();
    std::vector<int64_t> t1;
    t1.resize(SizeToLong(tensor_array_size_before));
    for (int64_t i = 0; i < SizeToLong(tensor_array_size_before); ++i) {
      t1[i] = i;
    }
    std::swap(t1[kIndex0], t1[scatter_tensor_axis]);
    AnfNodePtr transpose_1 = gen_g->PushBack({gen_g->NewOpInst(TRANSPOSE), matmul, CreateTuple(t1)});
    reduce_scatter_op = gen_g->PushBack({gen_g->NewOpInst(REDUCE_SCATTER, attrs), transpose_1});
    SetCommOpAttrs(&reduce_scatter_op, matmul);
    AnfNodePtr transpose_2 = gen_g->PushBack({gen_g->NewOpInst(TRANSPOSE), reduce_scatter_op, CreateTuple(t1)});
    return transpose_2;
  } else {
    reduce_scatter_op = gen_g->PushBack({gen_g->NewOpInst(REDUCE_SCATTER, attrs), matmul});
    SetCommOpAttrs(&reduce_scatter_op, matmul);
    return reduce_scatter_op;
  }
}

// PCL matmul
ReplaceGraphPtr GroupedMatmulInfo::replace_graph(const CNodePtr &cnode) {
  if ((enable_nd_tp_ && ndtp_w_all_gather_axis_ != -1) || forward_reduce_scatter_axis_ != -1) {
    // 1. support insert all gather for weight in high dimension tensor parallel when enable_nd_tp_ = true and
    // ndtp_w_all_gather_axis_ != -1
    // 2. support insert forward reducescatter in any axis of the output when forward_reduce_scatter_axis_ != -1
    GenerateGraph gen_g = GenerateGraph(attrs_);
    if (gen_g.Init(cnode) != SUCCESS) {
      MS_LOG(EXCEPTION) << name_ << "GenerateGraph Init failed";
    }
    std::vector<std::pair<AnfNodePtr, int64_t>> input_nodes = {};
    AnfNodePtr output_node = GetInputOutputNodeForNDTP(cnode, nullptr, &gen_g, &input_nodes);
    replace_graph_ = std::make_shared<std::pair<std::vector<std::pair<AnfNodePtr, int64_t>>, AnfNodePtr>>(
      std::make_pair(input_nodes, output_node));
    return replace_graph_;
  }
  return nullptr;
}

REGISTER(GroupedMatmulInfo);
}  // namespace parallel
}  // namespace mindspore
