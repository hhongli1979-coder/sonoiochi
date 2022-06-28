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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_INFER_SHAPE_UTILS_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_INFER_SHAPE_UTILS_H_

#include <vector>
#include <utility>
#include "plugin/device/ascend/optimizer/ffts_plus/modify/op_cut/op_cut.h"

namespace mindspore {
namespace opt {
// shape dim slice range for [start_dim, end_dim)
using DimRange = std::pair<size_t, size_t>;

class InferShapeUtils {
 public:
  static bool IsCutInputTensor(const CutPlan &cut_plan, int32_t input_idx);
  static bool IsCutOutputTensor(const CutPlan &cut_plan, int32_t output_idx);
  static std::vector<int64_t> GetAxisOfInputTensor(const CutPlan &cut_plan, int32_t input_idx);
  static std::vector<int64_t> GetAxisOfOutputTensor(const CutPlan &cut_plan, int32_t output_idx);
  static bool ConvertShape2ShapeRange(size_t dim_value, size_t cut, std::vector<DimRange> *dst_range_vec);
  static void ConvertShapeRange2SliceShapeRange(const DimRange &range, const std::vector<size_t> &shape, size_t axis,
                                                std::vector<std::vector<size_t>> *slice_range);
  static bool GetBroadShapeRange(const std::vector<DimRange> &orig_range, size_t target_cut,
                                 std::vector<DimRange> *target_range);
  static bool SeparateShapeRange(const std::vector<DimRange> &orig_range, size_t orig_cut, size_t target_cut,
                                 bool is_depth, std::vector<DimRange> *target_range);
  static bool AggregateShapeRange(const std::vector<DimRange> &orig_range, size_t orig_cut, size_t target_cut,
                                  bool is_depth, std::vector<DimRange> *target_range);
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_INFER_SHAPE_UTILS_H_
