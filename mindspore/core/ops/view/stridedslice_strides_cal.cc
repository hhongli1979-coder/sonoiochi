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
#include "stridedslice_strides_cal.h"

namespace mindspore::ops {
constexpr size_t kStridedSliceInputsNum = 4;
void VectorInsertBegin(std::vector<int64_t> *vec, size_t number, size_t dst_size) {
  if ((*vec).size() >= dst_size) {
    return;
  }
  for (size_t i = 0; i < dst_size - (*vec).size(); ++i) {
    (void)vec->insert(vec->begin(), number);
  }
}

bool CheckAttrIsNull(const PrimitivePtr &primitive) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto begin_mask = GetValue<int64_t>(primitive->GetAttr(kBeginMask));
  auto end_mask = GetValue<int64_t>(primitive->GetAttr(kEndMask));
  auto ellipsis_mask = GetValue<int64_t>(primitive->GetAttr(kEllipsisMask));
  auto new_axis_mask = GetValue<int64_t>(primitive->GetAttr(kNewAxisMask));
  auto shrink_axis_mask = GetValue<int64_t>(primitive->GetAttr(kShrinkAxisMask));
  if (begin_mask == 0 && end_mask == 0 && ellipsis_mask == 0 && new_axis_mask == 0 && shrink_axis_mask == 0) {
    return true;
  }
  return false;
}

// Torch Slice
TensorStorageInfoPtr StridedSliceCalc(const PrimitivePtr &prim, const std::vector<ValuePtr> &inputs) {
  if (!CheckAttrIsNull(prim) || inputs.size() != kStridedSliceInputsNum) {
    return nullptr;
  }
  auto input_tensor = inputs[0]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(input_tensor);
  auto size = input_tensor->shape().size();
  StridesVecotr old_strides;
  ShapeVector old_shape;
  size_t storage_offset{0};
  auto &storage_info = input_tensor->storage_info();
  if (storage_info == nullptr) {
    old_shape = input_tensor->shape();
    old_strides = GetOriStrides(old_shape);
  } else {
    old_shape = storage_info->shape;
    old_strides = storage_info->strides;
    storage_offset = storage_info->storage_offset;
  }
  auto begin = GetValue<std::vector<int64_t>>(inputs[1]);
  auto end = GetValue<std::vector<int64_t>>(inputs[2]);
  auto step = GetValue<std::vector<int64_t>>(inputs[3]);
  VectorInsertBegin(&begin, 0, size);
  VectorInsertBegin(&end, size, size);
  VectorInsertBegin(&step, 1, size);

  for (size_t i = 0; i < begin.size(); ++i) {
    auto start = begin[i];
    storage_offset += start * old_strides[i];
  }
  ShapeVector new_shape;
  auto new_strides = old_strides;
  for (size_t i = 0; i < size; ++i) {
    auto dim = DynamicDimWrap(i, input_tensor->shape().size());
    auto len = end[dim] - begin[dim];
    (void)new_shape.emplace_back((len + step[dim] - 1) / step[dim]);
    new_strides[dim] *= step[dim];
  }

  auto new_storage_info =
    std::make_shared<TensorStorageInfo>(new_shape, new_strides, storage_offset,old_shape,old_strides, IsContiguous(new_shape, new_strides));
  return new_storage_info;
}

REG_VIEW_STRIDES_CALC_FUN(StridedSlice, StridedSliceCalc);
}  // namespace mindspore::ops