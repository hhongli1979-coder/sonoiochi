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
#include <vector>
#include <memory>
#include "ops/view/unstack_strides_calc.h"

namespace mindspore::ops {
TensorStorageInfoPtrList UnstackCalc(const PrimitivePtr &prim, const std::vector<ValuePtr> &inputs) {
  if (inputs.size() != 2) {
    return {};
  }

  if (inputs[0] == nullptr || inputs[1] == nullptr) {
    return {};
  }

  if (!inputs[0]->isa<tensor::Tensor>() || !inputs[1]->isa<Int64Imm>()) {
    return {};
  }

  TensorStorageInfoPtrList res_storage_info;

  auto tensor = inputs[0]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(tensor);
  auto dim = GetValue<int64_t>(inputs[1]);

  auto old_tensor_info = GetOldTensorInfo(tensor);

  auto oldShape = old_tensor_info->old_shape;
  auto oldStrides = old_tensor_info->old_strides;
  auto oldStorageOffset = old_tensor_info->old_offset;
  const auto ndims = oldShape.size();
  dim = DynamicDimWrap(dim, ndims);
  int64_t size = oldShape[dim];
  // 构建基于dim的size个新的newShape 和newStrides
  for (int64_t d = 0; d < size; d++) {
    ShapeVector newShape(oldShape.begin(), oldShape.end());
    StridesVecotr newStrides(oldStrides.begin(), oldStrides.end());
    newShape.erase(newShape.begin() + dim);
    newStrides.erase(newStrides.begin() + dim);
    bool is_contiguous = IsContiguous(newShape, newStrides);
    auto newStorageInfo = std::make_shared<TensorStorageInfo>(
      newShape, newStrides, oldStorageOffset, old_tensor_info->ori_shape, old_tensor_info->ori_strides, is_contiguous);
    res_storage_info.push_back(newStorageInfo);
  }
  return res_storage_info;
}
REG_VIEW_STRIDES_CALC_FUN(Unstack, UnstackCalc);

}  // namespace mindspore::ops
