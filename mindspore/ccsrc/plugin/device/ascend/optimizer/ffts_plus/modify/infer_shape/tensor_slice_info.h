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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_TENSOR_SLICE_INFO_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_TENSOR_SLICE_INFO_H_
#include <vector>
#include <memory>
#include <utility>
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/infer_shape_utils.h"

namespace mindspore {
namespace opt {
class TensorSliceInfo {
 public:
  explicit TensorSliceInfo(size_t tensor_idx) : idx_(tensor_idx) {}
  TensorSliceInfo(size_t tensor_idx, const std::vector<int64_t> shape);
  ~TensorSliceInfo() = default;

  bool UpdateShapeRangeAndOthers(size_t cut_value, size_t axis, bool is_depth, std::vector<DimRange> *range_vec);
  void CopyShapeAndRangeStart(size_t cut_value);
  bool CutShapeAndRangeWithOneNode(size_t cut_value, size_t axis);

  size_t GetTensorIdx() const { return idx_; }
  int64_t GetCutNum() const;
  std::vector<int64_t> GetCutList() const { return cut_list_; }
  std::vector<int64_t> GetShapeBySliceIdx(size_t slice_idx) const;
  std::vector<int64_t> GetShapeRangeStartBySliceIdx(size_t slice_idx) const;

 private:
  void CutShapeAndRangeStart(size_t cut_value, size_t axis, const std::vector<DimRange> &range_vec);

  // input or output index
  size_t idx_;
  // if is depth
  bool is_depth_ = true;
  // cut length for each dim
  std::vector<int64_t> cut_list_;
  // shapes after node sliced, size of total node slice num
  std::vector<std::vector<int64_t>> shapes_;
  // start index for sliced shapes in orig shape, size of total node slice num
  std::vector<std::vector<int64_t>> shape_range_start_;
};

using TensorSliceInfoPtr = std::shared_ptr<TensorSliceInfo>;
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_TENSOR_SLICE_INFO_H_
