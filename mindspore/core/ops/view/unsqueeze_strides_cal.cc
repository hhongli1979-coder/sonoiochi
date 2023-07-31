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

#include "unsqueeze_strides_cal.h"

namespace mindspore::ops {
constexpr size_t kUnSqueezeInputsNum = 2;
// Torch Slice
TensorStorageInfoPtr UnSqueezeCalc(const PrimitivePtr &prim, const std::vector<ValuePtr> &inputs) {
  if (inputs.size() != kUnSqueezeInputsNum) {
    return nullptr;
  }
  auto input_tensor = inputs[0]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(input_tensor);
  ShapeVector old_shape;
  StridesVecotr old_strides;
  auto &storage_info = input_tensor->storage_info();
  if (storage_info == nullptr) {
    old_shape = input_tensor->shape();
    old_strides = GetOriStrides(old_shape);
  } else {
    old_shape = storage_info->shape;
    old_strides = storage_info->strides;
  }

  int64_t dim_size = old_shape.size();
  auto axis = GetValue<int64_t>(inputs[1]);
  axis = DynamicDimWrap(axis, old_shape.size());
  int64_t new_strides = axis >= dim_size ? 1 : old_shape[axis] * old_strides[axis];
  (void)old_strides.insert(old_strides.begin() + axis, new_strides);
  (void)old_shape.insert(old_shape.begin() + axis, 1);
  auto new_storage_info =
    std::make_shared<TensorStorageInfo>(old_shape, old_strides, IsContiguous(old_shape, old_strides));
  return new_storage_info;
}

REG_VIEW_STRIDES_CALC_FUN(UnSqueeze, UnSqueezeCalc);
}  // namespace mindspore::ops