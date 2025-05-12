/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include <memory>
#include <set>
#include "ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"
#include "view/slice_ext_strides_calc.h"

namespace {
constexpr size_t kSliceExtInputsNum = 5;
}

namespace mindspore::ops {
TensorStorageInfoPtrList SliceExtBasicTypeCalc(const PrimitivePtr &prim,
                                               const mindspore::tensor::BaseTensorPtr &input_tensor, const int64_t &dim,
                                               const int64_t &start, const int64_t &end, const int64_t &step) {
  auto old_tensor_info = GetOldTensorInfo(input_tensor);
  MS_EXCEPTION_IF_NULL(old_tensor_info);
  auto old_shape = old_tensor_info->old_shape;
  auto old_strides = old_tensor_info->old_strides;
  MS_CHECK_VALUE(step > 0, "slice step must be positive");
  int dim_size = SizeToLong(old_shape.size());
  MS_CHECK_VALUE(dim_size > 0, "slice cannot be applied to a 0-dim tensor.");

  auto new_dim = DynamicDimWrap(dim, dim_size);
  auto dim_value = old_shape[new_dim];
  auto new_start = start < 0 ? start + dim_value : start;
  auto new_end = end < 0 ? end + dim_value : end;

  if (new_start < 0) {
    new_start = 0;
  } else if (new_start > dim_value) {
    new_start = dim_value;
  }

  if (new_end < new_start) {
    new_end = new_start;
  } else if (new_end > dim_value) {
    new_end = dim_value;
  }

  auto len = new_end - new_start;

  auto new_shape = old_shape;
  new_shape[new_dim] = (len + step - 1) / step;
  auto new_strides = old_strides;
  new_strides[new_dim] *= step;
  size_t new_storage_offset = old_tensor_info->old_offset + LongToSize(start * old_strides[dim]);

  auto new_storage_info =
    std::make_shared<TensorStorageInfo>(new_shape, new_strides, new_storage_offset, old_tensor_info->ori_shape,
                                        old_tensor_info->ori_strides, IsContiguous(new_shape, new_strides));
  return {new_storage_info};
}

TensorStorageInfoPtrList SliceExtCalc(const PrimitivePtr &prim, const std::vector<ValuePtr> &inputs) {
  auto input_tensor = inputs[kInputIndex0]->cast<tensor::BaseTensorPtr>();
  auto dim = GetValue<int64_t>(inputs[kInputIndex1]);
  auto start = GetValue<int64_t>(inputs[kInputIndex2]);
  auto end = GetValue<int64_t>(inputs[kInputIndex3]);
  auto step = GetValue<int64_t>(inputs[kInputIndex4]);
  return SliceExtBasicTypeCalc(prim, input_tensor, dim, start, end, step);
}

REG_VIEW_STRIDES_CALC_FUN(SliceExt, SliceExtCalc);
}  // namespace mindspore::ops
