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

#include "broadcast_to_strides_calc.h"

namespace mindspore::ops {
constexpr size_t kBroadCastToInputsNum = 1;
bool BroadcastToCheck(const std::vector<int64_t> &input_x, const std::vector<int64_t> &x_shape) {
  auto outer_dim_offset = input_x.size() - x_shape.size();
  bool flag = true;
  if (input_x.end() == find(input_x.begin(), input_x.end(), -1)) {
    flag = false;
  } else {
    flag = true;
  }
  if (flag) {
    for (size_t i = 0; i < input_x.size(); i++) {
      if (input_x[i] == -1) {
        if (i < outer_dim_offset) {
          return false;
        }
      }
    }
  }
  auto x_shape_ptr = std::make_shared<abstract::Shape>(input_x);
  for (size_t i = 0; i < x_shape.size(); i++) {
    if (x_shape[i] == -1) {
      continue;
    }
    if (input_x[i + outer_dim_offset] != x_shape[i] && x_shape[i] != 1) {
      return false;
    }
  }
  return true;
}
// Torch expand
TensorStorageInfoPtr BroadCastToCalc(const PrimitivePtr &prim, const std::vector<ValuePtr> &inputs) {
  if (inputs.size() != kBroadCastToInputsNum) {
    return nullptr;
  }
  auto input_tensor = inputs[0]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(input_tensor);
  auto value_ptr = prim->GetAttr(kShape);
  MS_EXCEPTION_IF_NULL(value_ptr);
  auto input_x = GetValue<std::vector<int64_t>>(value_ptr);
  if (input_x.empty()) {
    MS_EXCEPTION(ValueError) << value_ptr;
  }
  StridesVecotr old_strides;
  ShapeVector old_shape;
  size_t old_storage_offset{0};
  auto &storage_info = input_tensor->storage_info();
  if (storage_info == nullptr) {
    old_shape = input_tensor->shape();
    old_strides = GetOriStrides(old_shape);
  } else {
    old_shape = storage_info->shape;
    old_strides = storage_info->strides;
    old_storage_offset = storage_info->storage_offset;
  }
  if (!BroadcastToCheck(input_x, old_shape)) {
    return nullptr;
  }
  auto ndim = input_x.size();
  auto tensor_ndim = old_shape.size();
  std::vector<int64_t> new_strides(ndim);
  if (tensor_ndim == 0) {
    auto new_storage_info = std::make_shared<TensorStorageInfo>(input_x, new_strides, old_shape, old_strides,
                                                                IsContiguous(input_x, new_strides));
    return new_storage_info;
  }
  std::vector<int64_t> new_shape(ndim);
  for (int i = ndim - 1; i >= 0; --i) {
    auto offset = ndim - 1 - i;
    auto dim = tensor_ndim - 1 - offset;
    auto size = (dim >= 0) ? old_shape[dim] : 1;
    auto stride = (dim >= 0) ? old_strides[dim] : new_shape[i + 1] * new_strides[i + 1];
    auto target_size = input_x[i];
    if (target_size == -1) {
      target_size = size;
    }
    if (size != target_size) {
      size = target_size;
      stride = 0;
    }
    new_shape[i] = size;
    new_strides[i] = stride;
  }
  auto new_storage_info = std::make_shared<TensorStorageInfo>(new_shape, new_strides, old_storage_offset, old_shape,
                                                              old_strides, IsContiguous(new_shape, new_strides));
  return new_storage_info;
}

REG_VIEW_STRIDES_CALC_FUN(BroadcastTo, BroadCastToCalc);
}  // namespace mindspore::ops