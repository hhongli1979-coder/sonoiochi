/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#include <algorithm>
#include <memory>
#include "ops/view/split_strides_calc.h"

namespace {
constexpr size_t kSplitInputsNum = 3;
}

namespace mindspore::ops {
bool SplitInputsCheck(const ValuePtr &split_size_or_sections, const int64_t &axis,
                      const std::vector<int64_t> &tensor_shape) {
  if (axis < 0 || axis >= (int64_t)tensor_shape.size()) {
    return false;
  }

  if (split_size_or_sections->isa<Int64Imm>()) {
    int64_t split_size = GetValue<int64_t>(split_size_or_sections);
    if (split_size <= 0) {
      return false;
    }
  }

  if (split_size_or_sections->isa<ValueSequence>()) {
    auto split_sections = GetValue<std::vector<int64_t>>(split_size_or_sections);
    int64_t sections_sum = 0;
    for (const auto it : split_sections) {
      if (it < 0) {
        return false;
      }
      sections_sum += it;
    }

    if (sections_sum != tensor_shape[axis]) {
      return false;
    }
  }
  return true;
}

TensorStorageInfoPtrList SplitCalc(const PrimitivePtr &prim, const std::vector<ValuePtr> &inputs) {
  if (inputs.size() != kSplitInputsNum) {
    return {};
  }
  auto input_tensor = inputs[0]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(input_tensor);

  if (!inputs[1]->isa<ValueSequence>() && !inputs[1]->isa<Int64Imm>()) {
    MS_LOG(EXCEPTION) << "The type of 1-th param is invalid";
  }

  auto old_tensor_info = GetOldTensorInfo(input_tensor);
  MS_EXCEPTION_IF_NULL(old_tensor_info);
  auto old_shape = old_tensor_info->old_shape;
  auto old_strides = old_tensor_info->old_strides;
  auto old_storage_offset = old_tensor_info->old_offset;
  int64_t axis = GetValue<int64_t>(inputs[2]);

  if (!SplitInputsCheck(inputs[1], axis, old_shape)) {
    return {};
  }

  std::vector<int64_t> split_sections;

  if (inputs[1]->isa<ValueSequence>()) {
    split_sections = GetValue<std::vector<int64_t>>(inputs[1]);
  }

  if (inputs[1]->isa<Int64Imm>()) {
    int64_t split_size = GetValue<int64_t>(inputs[1]);
    int64_t num_splits = std::max<int64_t>((old_shape[axis] + split_size - 1) / split_size, 1);
    int64_t last_split_size = split_size - (split_size * num_splits - old_shape[axis]);
    for (int idx = 0; idx < num_splits; idx++) {
      auto length = idx < num_splits - 1 ? split_size : last_split_size;
      split_sections.emplace_back(length);
    }
  }

  std::vector<TensorStorageInfoPtr> storage_info_list;

  size_t begin_pos = 0;
  for (size_t idx = 0; idx < split_sections.size(); idx++) {
    auto new_shape = old_shape;
    new_shape[axis] = split_sections[idx];
    auto new_strides = old_strides;

    size_t new_storage_offset = old_storage_offset + begin_pos * new_strides[axis];
    begin_pos += split_sections[idx];

    auto new_storage_info =
      std::make_shared<TensorStorageInfo>(new_shape, new_strides, new_storage_offset, old_tensor_info->ori_shape,
                                          old_tensor_info->ori_strides, IsContiguous(new_shape, new_strides));
    storage_info_list.emplace_back(new_storage_info);
  }

  return storage_info_list;
}

REG_VIEW_STRIDES_CALC_FUN(Split, SplitCalc);
}  // namespace mindspore::ops
