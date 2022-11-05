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

#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/tensor_slice_info.h"
#include <numeric>
#include <functional>
#include "base/base.h"

namespace mindspore {
namespace opt {
TensorSliceInfo::TensorSliceInfo(size_t tensor_idx, const std::vector<int64_t> shape) {
  idx_ = tensor_idx;
  cut_list_ = std::vector<int64_t>(shape.size(), 1);
  shapes_.push_back(shape);
  shape_range_start_.emplace_back(shape.size(), 0);
}

bool TensorSliceInfo::UpdateShapeRangeAndOthers(size_t cut_value, size_t axis, bool is_depth,
                                                std::vector<DimRange> *range_vec) {
  MS_EXCEPTION_IF_NULL(range_vec);
  if (cut_value < range_vec->size()) {
    // cut num of next node is greater than current node, need aggregate
    std::vector<DimRange> target_range_vec;
    if (!InferShapeUtils::AggregateShapeRange(*range_vec, range_vec->size(), cut_value, is_depth, &target_range_vec)) {
      MS_LOG(ERROR) << "Aggregate shape range failed! Original shape range: " << *range_vec
                    << ", cut_value: " << cut_value << ", is_depth: " << is_depth;
      return false;
    }
    *range_vec = target_range_vec;
  } else if (cut_value > range_vec->size()) {
    // cut num of next node is smaller than current node, need separate
    std::vector<DimRange> target_range_vec;
    if (!InferShapeUtils::SeparateShapeRange(*range_vec, range_vec->size(), cut_value, is_depth, &target_range_vec)) {
      MS_LOG(ERROR) << "Separate shape range failed! Original shape range: " << *range_vec
                    << ", cut_value: " << cut_value << ", is_depth: " << is_depth;
      return false;
    }
    *range_vec = target_range_vec;
  }

  CutShapeAndRangeStart(cut_value, axis, *range_vec);
  cut_list_[axis] = cut_value;
  is_depth_ = is_depth;
  return true;
}

void TensorSliceInfo::CutShapeAndRangeStart(size_t cut_value, size_t axis, const std::vector<DimRange> &range_vec) {
  if (cut_value != range_vec.size()) {
    MS_LOG(EXCEPTION) << "The size of shape range vec should be same with cut value, but got shape range vec size: "
                      << range_vec.size() << ", cut value: " << cut_value;
  }
  std::vector<std::vector<int64_t>> new_shapes;
  for (auto &shape : shapes_) {
    for (size_t i = 0; i < cut_value; ++i) {
      shape[axis] = range_vec[i].second - range_vec[i].first;
      new_shapes.push_back(shape);
    }
  }
  shapes_ = new_shapes;

  std::vector<std::vector<int64_t>> new_shape_range_start;
  for (auto &range_start : shape_range_start_) {
    for (size_t i = 0; i < cut_value; ++i) {
      range_start[axis] = range_vec[i].first;
      new_shape_range_start.push_back(range_start);
    }
  }
  shape_range_start_ = new_shape_range_start;
}

void TensorSliceInfo::CopyShapeAndRangeStart(size_t cut_value) {
  // tensor not sliced, just copy slice_num of shape and shape_range_start
  std::vector<std::vector<int64_t>> new_shapes;
  for (auto &shape : shapes_) {
    for (size_t i = 0; i < cut_value; ++i) {
      new_shapes.push_back(shape);
    }
  }
  shapes_ = new_shapes;

  std::vector<std::vector<int64_t>> new_shape_range_start;
  for (auto &range_start : shape_range_start_) {
    for (size_t i = 0; i < cut_value; ++i) {
      new_shape_range_start.push_back(range_start);
    }
  }
  shape_range_start_ = new_shape_range_start;
}

bool TensorSliceInfo::CutShapeAndRangeWithOneNode(size_t cut_value, size_t axis) {
  if (shapes_.empty()) {
    MS_LOG(ERROR) << "Shape in " << idx_ << "th tensor is empty.";
    return false;
  }
  auto shape = shapes_[0];
  if (axis >= shape.size()) {
    MS_LOG(ERROR) << "Axis [" << axis << "] out of range, shape size: " << shape.size();
    return false;
  }
  std::vector<DimRange> range_vec;
  if (!InferShapeUtils::ConvertShape2ShapeRange(shape[axis], cut_value, &range_vec)) {
    MS_LOG(ERROR) << "ConvertShape2ShapeRange failed!";
    return false;
  }
  if (!UpdateShapeRangeAndOthers(cut_value, axis, false, &range_vec)) {
    MS_LOG(ERROR) << "Update " << axis << "th tensor slice shape failed!";
    return false;
  }
  return true;
}

int64_t TensorSliceInfo::GetCutNum() const {
  return std::accumulate(cut_list_.begin(), cut_list_.end(), static_cast<int64_t>(1), std::multiplies<int64_t>());
}

std::vector<int64_t> TensorSliceInfo::GetShapeBySliceIdx(size_t slice_idx) const {
  size_t slice_size = shapes_.size();
  if (slice_idx < slice_size) {
    return shapes_[slice_idx];
  } else if (slice_size == 1) {
    return shapes_[0];
  } else {
    MS_LOG(EXCEPTION) << "Shape has slice size " << slice_size << ", but got slice idx " << slice_idx << ".";
  }
}

std::vector<int64_t> TensorSliceInfo::GetShapeRangeStartBySliceIdx(size_t slice_idx) const {
  size_t slice_size = shape_range_start_.size();
  if (slice_idx < slice_size) {
    return shape_range_start_[slice_idx];
  } else if (slice_size == 1) {
    return shape_range_start_[0];
  } else {
    MS_LOG(EXCEPTION) << "Shape range start has slice size " << slice_size << ", but got slice idx " << slice_idx
                      << ".";
  }
}
}  // namespace opt
}  // namespace mindspore
