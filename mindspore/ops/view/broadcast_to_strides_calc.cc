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

#include "view/broadcast_to_strides_calc.h"
#include <memory>
#include <string>
#include "utils/check_convert_utils.h"
#include "mindspore/ops/op_def/array_op_name.h"

namespace mindspore::ops {
namespace {
inline static bool BroadcastToCheck(const std::string &prim_name, const std::vector<int64_t> &proposed_shape,
                                    const std::vector<int64_t> &x_shape) {
  CheckAndConvertUtils::Check("x shape", SizeToLong(x_shape.size()), kLessEqual, SizeToLong(proposed_shape.size()),
                              "BroadcastTo");
  auto outer_dim_offset = proposed_shape.size() - x_shape.size();
  bool flag = true;
  if (proposed_shape.end() == find(proposed_shape.begin(), proposed_shape.end(), -1)) {
    flag = false;
  } else {
    flag = true;
  }
  if (flag) {
    for (size_t i = 0; i < proposed_shape.size(); i++) {
      if (proposed_shape[i] == -1) {
        if (i < outer_dim_offset) {
          MS_EXCEPTION(ValueError) << "For '" << prim_name
                                   << "', -1 in init shape is in an incompatible "
                                      "location with given input tensor, -1 index in init shape: "
                                   << i << " but -1 can only be in index" << x_shape.size()
                                   << "onwards for this input.";
          return false;
        }
      }
    }
  }
  for (size_t i = 0; i < x_shape.size(); i++) {
    if (proposed_shape[i + outer_dim_offset] == -1) {
      continue;
    }
    if (proposed_shape[i + outer_dim_offset] != x_shape[i] && x_shape[i] != 1) {
      MS_EXCEPTION(ValueError)
        << "For '" << prim_name
        << "', in order to broadcast, each dimension pair must be equal or input dimension is 1 or target "
           "dimension is -1. But got x_shape: "
        << ShapeVectorToStr(x_shape) << ", target shape: " << ShapeVectorToStr(proposed_shape) << ".";
      return false;
    }
  }
  return true;
}
}  // namespace

TensorStorageInfoPtrList BroadCastToStrideCalc(const OldTensorInfoPtr old_tensor_info,
                                               const std::vector<int64_t> &proposed_shape) {
  auto old_shape = old_tensor_info->old_shape;
  auto old_strides = old_tensor_info->old_strides;
  auto old_storage_offset = old_tensor_info->old_offset;
  if (!BroadcastToCheck(kBroadcastToOpName, proposed_shape, old_shape)) {
    return {};
  }
  int64_t ndim = SizeToInt(proposed_shape.size());
  int64_t tensor_ndim = SizeToInt(old_shape.size());
  std::vector<int64_t> new_strides(ndim);
  if (tensor_ndim == 0) {
    auto new_storage_info =
      std::make_shared<TensorStorageInfo>(proposed_shape, new_strides, old_storage_offset, old_tensor_info->ori_shape,
                                          old_tensor_info->ori_strides, IsContiguous(proposed_shape, new_strides));
    return {new_storage_info};
  }
  std::vector<int64_t> new_shape(ndim);
  for (int64_t i = ndim - 1; i >= 0; --i) {
    int64_t offset = ndim - 1 - i;
    int64_t dim = tensor_ndim - 1 - offset;
    auto size = (dim >= 0) ? old_shape[dim] : 1;
    auto stride = (dim >= 0) ? old_strides[dim] : new_shape[i + 1] * new_strides[i + 1];
    auto target_size = proposed_shape[i];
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
  auto new_storage_info =
    std::make_shared<TensorStorageInfo>(new_shape, new_strides, old_storage_offset, old_tensor_info->ori_shape,
                                        old_tensor_info->ori_strides, IsContiguous(new_shape, new_strides));
  return {new_storage_info};
}

TensorStorageInfoPtrList BroadcastToBasicTypeCalc(const mindspore::tensor::TensorPtr &input_tensor,
                                                  const std::vector<int64_t> &shape) {
  auto old_tensor_info = GetOldTensorInfo(input_tensor);
  return BroadCastToStrideCalc(old_tensor_info, shape);
}

TensorStorageInfoPtrList BroadcastToCalc(const PrimitivePtr &prim, const std::vector<ValuePtr> &inputs) {
  if (!inputs[kInputIndex0]->isa<tensor::Tensor>()) {
    return {};
  }
  auto input_tensor = inputs[kInputIndex0]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(input_tensor);
  auto proposed_shape = GetValue<std::vector<int64_t>>(inputs[kInputIndex1]);
  return BroadcastToBasicTypeCalc(input_tensor, proposed_shape);
}

REG_VIEW_STRIDES_CALC_FUN(BroadcastTo, BroadcastToCalc);
}  // namespace mindspore::ops
