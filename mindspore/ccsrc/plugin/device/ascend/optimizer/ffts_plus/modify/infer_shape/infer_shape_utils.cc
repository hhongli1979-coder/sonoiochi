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

#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/infer_shape_utils.h"
#include <vector>
#include <functional>
#include <algorithm>

namespace mindspore {
namespace opt {
bool InferShapeUtils::IsCutInputTensor(const CutPlan &cut_plan, int32_t input_idx) {
  return std::any_of(cut_plan.in_tensor_cuts.begin(), cut_plan.in_tensor_cuts.end(),
                     [&input_idx](const TensorCut &tensor_cut) { return tensor_cut.tensor_idx == input_idx; });
}

bool InferShapeUtils::IsCutOutputTensor(const CutPlan &cut_plan, int32_t output_idx) {
  return std::any_of(cut_plan.out_tensor_cuts.begin(), cut_plan.out_tensor_cuts.end(),
                     [&output_idx](const TensorCut &tensor_cut) { return tensor_cut.tensor_idx == output_idx; });
}

std::vector<int64_t> InferShapeUtils::GetAxisOfInputTensor(const CutPlan &cut_plan, int32_t input_idx) {
  auto &in_tensor_cuts = cut_plan.in_tensor_cuts;
  auto tensor_cut_iter =
    std::find_if(in_tensor_cuts.begin(), in_tensor_cuts.end(),
                 [input_idx](const TensorCut &tensor_cut) { return tensor_cut.tensor_idx == input_idx; });
  if (tensor_cut_iter == in_tensor_cuts.end()) {
    return {};
  }
  return tensor_cut_iter->axes;
}

std::vector<int64_t> InferShapeUtils::GetAxisOfOutputTensor(const CutPlan &cut_plan, int32_t output_idx) {
  auto &out_tensor_cuts = cut_plan.out_tensor_cuts;
  auto tensor_cut_iter =
    std::find_if(out_tensor_cuts.begin(), out_tensor_cuts.end(),
                 [output_idx](const TensorCut &tensor_cut) { return tensor_cut.tensor_idx == output_idx; });
  if (tensor_cut_iter == out_tensor_cuts.end()) {
    return {};
  }
  return tensor_cut_iter->axes;
}

bool InferShapeUtils::ConvertShape2ShapeRange(size_t dim_value, size_t cut, std::vector<DimRange> *dst_range_vec) {
  // Example: dim_value = 8, cut = 3 --> dst_range_vec = [0,3) [3,6) [6,8)
  MS_EXCEPTION_IF_NULL(dst_range_vec);
  if (cut == 0) {
    MS_LOG(WARNING) << "Cut num should not be 0.";
    return false;
  }
  if (cut > dim_value) {
    MS_LOG(WARNING) << "Cut num [" << cut << "]should not be greater than dim value [" << dim_value << "].";
    return false;
  }

  size_t each_dim = dim_value / cut;
  size_t mod = dim_value % cut;
  size_t start = 0;
  for (size_t i = 0; i < cut; ++i) {
    size_t real_dim = each_dim;
    if (mod > 0) {
      ++real_dim;
      --mod;
    }
    dst_range_vec->emplace_back(start, start + real_dim);
    start += real_dim;
  }
  return true;
}

void InferShapeUtils::ConvertShapeRange2SliceShapeRange(const DimRange &range, const std::vector<int64_t> &shape,
                                                        size_t axis, std::vector<std::vector<int64_t>> *slice_range) {
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i == axis) {
      slice_range->push_back({range.first, range.second});
    } else {
      slice_range->push_back({});
    }
  }
}

bool InferShapeUtils::GetBroadShapeRange(const std::vector<DimRange> &orig_range, size_t target_cut,
                                         std::vector<DimRange> *target_range) {
  MS_EXCEPTION_IF_NULL(target_range);
  if (orig_range.empty()) {
    MS_LOG(ERROR) << "Original shape range is empty.";
    return false;
  }
  size_t max_dim = orig_range.back().second;
  MS_LOG(INFO) << max_dim;
  MS_LOG(INFO) << target_cut;
  for (auto range : orig_range) {
    MS_LOG(INFO) << range.first << " " << range.second;
  }
  ConvertShape2ShapeRange(max_dim, target_cut, target_range);
  return true;
}

bool InferShapeUtils::SeparateShapeRange(const std::vector<DimRange> &orig_range, size_t orig_cut, size_t target_cut,
                                         bool is_depth, std::vector<DimRange> *target_range) {
  MS_EXCEPTION_IF_NULL(target_range);
  if (orig_cut == 0) {
    MS_LOG(ERROR) << "Original cut num should not be 0.";
    return false;
  }
  if (orig_range.size() != orig_cut) {
    MS_LOG(ERROR) << "Shape range size does not match cut num.";
    return false;
  }

  MS_LOG(INFO) << is_depth;
  if (!is_depth) {
    if (!GetBroadShapeRange(orig_range, target_cut, target_range)) {
      return false;
    }
    return true;
  }

  if (target_cut % orig_cut != 0) {
    MS_LOG(ERROR) << "Can not separate with original cut num [" << orig_cut << "] and target cut num[" << target_cut
                  << "].";
    return false;
  }
  size_t separate_size = target_cut / orig_cut;
  target_range->clear();
  for (size_t i = 0; i < orig_cut; ++i) {
    size_t orig_dim_value = orig_range[i].second - orig_range[i].first;
    std::vector<DimRange> dst_range_vec;
    ConvertShape2ShapeRange(orig_dim_value, separate_size, &dst_range_vec);
    for (auto &dst_range : dst_range_vec) {
      dst_range.first = orig_range[i].first + dst_range.first;
      dst_range.second = orig_range[i].first + dst_range.second;
      target_range->push_back(dst_range);
    }
  }
  return true;
}

bool InferShapeUtils::AggregateShapeRange(const std::vector<DimRange> &orig_range, size_t orig_cut, size_t target_cut,
                                          bool is_depth, std::vector<DimRange> *target_range) {
  MS_EXCEPTION_IF_NULL(target_range);
  if (target_cut == 0) {
    MS_LOG(ERROR) << "Target cut num should not be 0.";
    return false;
  }
  if (orig_range.size() != orig_cut) {
    MS_LOG(ERROR) << "Shape range size does not match cut num.";
    return false;
  }

  if (!is_depth) {
    if (!GetBroadShapeRange(orig_range, target_cut, target_range)) {
      return false;
    }
    return true;
  }

  if (orig_cut % target_cut != 0) {
    MS_LOG(ERROR) << "Can not aggregate with original cut num [" << orig_cut << "] and target cut num[" << target_cut
                  << "].";
    return false;
  }
  size_t aggregate_size = orig_cut / target_cut;
  for (size_t i = 0; i < target_cut; ++i) {
    target_range->emplace_back(orig_range[i * aggregate_size].first,
                               orig_range[i * aggregate_size + aggregate_size - 1].second);
  }
  return true;
}
}  // namespace opt
}  // namespace mindspore
