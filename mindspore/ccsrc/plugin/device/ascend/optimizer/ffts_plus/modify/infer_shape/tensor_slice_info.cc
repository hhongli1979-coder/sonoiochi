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
#include "base/base.h"
#include <numeric>

namespace mindspore {
namespace opt {
TensorSliceInfo::TensorSliceInfo(size_t tensor_idx, const std::vector<size_t> shape) {
  idx_ = tensor_idx;
  cut_list_ = std::vector<size_t>(shape.size(), 1);
  shapes_.push_back(shape);
  shape_range_start_.emplace_back(shape.size(), 0);
}

void TensorSliceInfo::UpdateSliceShapeInfo(size_t cut_value, size_t axis, const std::vector<DimRange> &range_vec) {
  if (cut_value != range_vec.size()) {
    // TODO
    MS_LOG(EXCEPTION) << "The size of shape range vec should be same with cut value, but got shape range vec size: "
                      << range_vec.size() << ", cut value: " << cut_value;
  }
  CutShapeAndRangeStart(cut_value, axis, range_vec);
  cut_list_[axis] = cut_value;
}

void TensorSliceInfo::CutShapeAndRangeStart(size_t cut_value, size_t axis, const std::vector<DimRange> &range_vec) {
  if (cut_value != range_vec.size()) {
    MS_LOG(EXCEPTION) << "The size of shape range vec should be same with cut value, but got shape range vec size: "
                      << range_vec.size() << ", cut value: " << cut_value;
  }
  std::vector<std::vector<size_t>> new_shapes;
  for (auto &shape : shapes_) {
    for (size_t i = 0; i < cut_value; ++i) {
      shape[axis] = range_vec[i].second - range_vec[i].first;
      new_shapes.push_back(shape);
    }
  }
  shapes_ = new_shapes;

  std::vector<std::vector<size_t>> new_shape_range_start;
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
  std::vector<std::vector<size_t>> new_shapes;
  for (auto &shape : shapes_) {
    for (size_t i = 0; i < cut_value; ++i) {
      new_shapes.push_back(shape);
    }
  }
  shapes_ = new_shapes;

  std::vector<std::vector<size_t>> new_shape_range_start;
  for (auto &range_start : shape_range_start_) {
    for (size_t i = 0; i < cut_value; ++i) {
      new_shape_range_start.push_back(range_start);
    }
  }
  shape_range_start_ = new_shape_range_start;
}

size_t TensorSliceInfo::GetCutNum() {
  return std::accumulate(cut_list_.begin(), cut_list_.end(), static_cast<size_t>(1), std::multiplies<size_t>());
}
}  // namespace opt
}  // namespace mindspore