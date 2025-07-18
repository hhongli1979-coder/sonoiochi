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

#include "view/expand_dims_strides_calc.h"
#include <memory>

namespace mindspore::ops {
constexpr size_t kExpandDimsInputsNum = 2;

TensorStorageInfoPtrList ExpandDimsStrideCalc(const mindspore::ops::OldTensorInfoPtr &old_tensor_info,
                                              const int64_t &axis) {
  auto old_shape = old_tensor_info->old_shape;
  auto old_strides = old_tensor_info->old_strides;
  auto old_storage_offset = old_tensor_info->old_offset;

  auto new_shape = old_shape;
  auto new_strides = old_strides;

  int64_t dim_size = SizeToLong(new_shape.size());

  auto axis_new = DynamicDimWrap(axis, new_shape.size() + 1);
  int64_t tmp_strides = axis_new >= dim_size ? 1 : new_shape[axis_new] * new_strides[axis_new];
  (void)new_strides.insert(new_strides.begin() + axis_new, tmp_strides);
  (void)new_shape.insert(new_shape.begin() + axis_new, 1);
  auto new_storage_info =
    std::make_shared<TensorStorageInfo>(new_shape, new_strides, old_storage_offset, old_tensor_info->ori_shape,
                                        old_tensor_info->ori_strides, IsContiguous(new_shape, new_strides));
  return {new_storage_info};
}

TensorStorageInfoPtrList ExpandDimsBasicTypeCalc(const PrimitivePtr &prim,
                                                 const mindspore::tensor::TensorPtr &input_tensor,
                                                 const int64_t &axis) {
  auto old_tensor_info = GetOldTensorInfo(input_tensor);
  return ExpandDimsStrideCalc(old_tensor_info, axis);
}

namespace {
inline std::vector<int64_t> GetOriShapeStrides(const std::vector<int64_t> &shape) {
  if (shape.empty()) {
    return {};
  }

  std::vector<int64_t> ret(shape.size(), 1);
  int64_t strides = 1;
  for (size_t i = shape.size() - 1; i > 0; --i) {
    strides *= shape[i];
    ret[i - 1] = strides;
  }
  return ret;
}
}  // namespace

TensorStorageInfoPtr ExpandDimsBasicTypeCalc(const mindspore::tensor::TensorPtr &input_tensor, const int64_t &axis) {
  std::vector<int64_t> old_shape;
  std::vector<int64_t> old_strides;
  std::vector<int64_t> ori_shape;
  std::vector<int64_t> ori_strides;
  size_t old_offset{0};
  bool is_contiguous = true;

  const auto &input_tensor_storage = input_tensor->storage_info();
  if (input_tensor_storage == nullptr) {
    old_shape = input_tensor->shape();
    old_strides = GetOriShapeStrides(old_shape);
    ori_shape = old_shape;
    ori_strides = old_strides;
  } else {
    old_shape = input_tensor_storage->shape;
    old_strides = input_tensor_storage->strides;
    ori_shape = input_tensor_storage->ori_shape;
    ori_strides = input_tensor_storage->ori_strides;
    old_offset = input_tensor_storage->storage_offset;
    is_contiguous = input_tensor_storage->is_contiguous;
  }

  int64_t axis_new = DynamicDimWrap(axis, old_shape.size() + 1);
  int64_t old_dim = old_shape.size();

  auto &new_shape = old_shape;
  auto &new_strides = old_strides;
  int64_t new_stride = axis_new >= old_dim ? 1 : old_shape[axis_new] * old_strides[axis_new];
  (void)new_shape.insert(new_shape.begin() + axis_new, 1);
  (void)new_strides.insert(new_strides.begin() + axis_new, new_stride);

  auto new_storage_info =
    std::make_shared<TensorStorageInfo>(std::move(new_shape), std::move(new_strides), old_offset, std::move(ori_shape),
                                        std::move(ori_strides), is_contiguous);

  return new_storage_info;
}

TensorStorageInfoPtrList ExpandDimsCalc(const PrimitivePtr &prim, const std::vector<ValuePtr> &inputs) {
  if (!inputs[kInputIndex0]->isa<tensor::Tensor>() || !inputs[kInputIndex1]->isa<IntegerImm>()) {
    return {};
  }

  auto input_tensor = inputs[kInputIndex0]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(input_tensor);
  auto old_tensor_info = GetOldTensorInfo(input_tensor);
  auto axis = GetValue<int64_t>(inputs[kInputIndex1]);
  return ExpandDimsStrideCalc(old_tensor_info, axis);
}

REG_VIEW_STRIDES_CALC_FUN(ExpandDims, ExpandDimsCalc);
}  // namespace mindspore::ops
