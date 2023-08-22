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

#include "ops/view/gather_strides_calc.h"

namespace mindspore::ops {
constexpr size_t kGatherInputsMinNum = 3;
constexpr size_t kGatherInputsMaxNum = 4;

bool IsIndicesScalar(const ShapeVector &indices_shape) {
  if (indices_shape.empty()) {
    return true;
  }

  if (indices_shape.size() == 1 && indices_shape[0] == 1) {
    return true;
  }
  return false;
}

// Torch select
TensorStorageInfoPtr GatherCalc(const PrimitivePtr &prim, const std::vector<ValuePtr> &inputs) {
  if ((inputs.size() == kGatherInputsMaxNum && GetValue<int64_t>(inputs[3]) != 0) ||
      inputs.size() != kGatherInputsMinNum || !prim->HasAttr("is_view")) {
    return nullptr;
  }
  auto input_tensor = inputs[0]->cast<tensor::TensorPtr>();

  auto input_indices = inputs[1]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(input_tensor);
  MS_EXCEPTION_IF_NULL(input_indices);
  const auto &indices_shape = input_indices->shape();
  if (!IsIndicesScalar(indices_shape)) {
    return nullptr;
  }
  int64_t dim;
  if (inputs[2]->isa<tensor::Tensor>()) {
    auto dim_tensor = inputs[2]->cast<tensor::TensorPtr>();
    dim = *(static_cast<int64_t *>(dim_tensor->data_c()));
  } else {
    dim = GetValue<int64_t>(inputs[2]);
  }
  auto &storage_info = input_tensor->storage_info();
  StridesVecotr old_strides;
  ShapeVector old_shape;
  size_t storage_offset{0};
  if (storage_info == nullptr) {
    old_shape = input_tensor->shape();
    old_strides = GetOriStrides(old_shape);
  } else {
    old_shape = storage_info->shape;
    old_strides = storage_info->strides;
    storage_offset = storage_info->storage_offset;
  }
  dim = DynamicDimWrap(dim, old_shape.size());
  auto data = input_indices->data_c();
  if (input_indices->Dtype()->type_id() == kNumberTypeInt32) {
    auto index = reinterpret_cast<int32_t *>(data);
    storage_offset += (*index) * old_strides[dim];
  } else if (input_indices->Dtype()->type_id() == kNumberTypeInt64) {
    auto index = reinterpret_cast<int64_t *>(data);
    storage_offset += (*index) * old_strides[dim];
  }
  auto new_strides = old_strides;
  auto new_shape = old_shape;
  (void)new_shape.erase(new_shape.begin() + dim);
  (void)new_strides.erase(new_strides.begin() + dim);
  auto new_storage_info = std::make_shared<TensorStorageInfo>(new_shape, new_strides, storage_offset, old_shape,
                                                              old_strides, IsContiguous(new_shape, new_strides));
  return new_storage_info;
}

REG_VIEW_STRIDES_CALC_FUN(Gather, GatherCalc);
}  // namespace mindspore::ops