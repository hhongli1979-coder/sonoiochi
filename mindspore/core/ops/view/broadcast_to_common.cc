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

#include <memory>
#include <string>
#include "ops/view/broadcast_to_common.h"

namespace mindspore {
namespace ops {
bool BroadcastToCheck(const std::string &prim_name, const std::vector<int64_t> &tensor_shape,
                      const std::vector<int64_t> &x_shape) {
  if (x_shape.size() < tensor_shape.size()) {
    MS_EXCEPTION(ValueError)
      << "For '" << prim_name
      << "', each dimension pair, input_x shape and target shape must be equal or input dimension is 1 or target "
         "dimension is -1. But got input_x shape: "
      << tensor_shape << ", target shape: " << x_shape << ".";
    return false;
  }

  auto outer_dim_size = x_shape.size() - tensor_shape.size();
  for (size_t i = 0; i < outer_dim_size; i++) {
    if (x_shape[i] == -1) {
      MS_EXCEPTION(ValueError) << "For '" << prim_name
                               << "', -1 in init shape is in an incompatible "
                                  "location with given input tensor, -1 index in init shape: "
                               << i << " but -1 can only be in index" << x_shape.size() << "onwards for this input.";
      return false;
    }
  }

  for (size_t i = 0; i < tensor_shape.size(); i++) {
    if (x_shape[i + outer_dim_size] == -1) {
      continue;
    }
    if (x_shape[i + outer_dim_size] != tensor_shape[i] && tensor_shape[i] != 1) {
      MS_EXCEPTION(ValueError)
        << "For '" << prim_name
        << "', in order to broadcast, each dimension pair must be equal or input dimension is 1 or target "
           "dimension is -1. But got x_shape: "
        << tensor_shape << ", target shape: " << x_shape << ".";
      return false;
    }
  }

  return true;
}

TensorStorageInfoPtrList CalcBroadcastToStorageInfo(const std::string &prim_name,
                                                    const OldTensorInfoPtr &old_tensor_info,
                                                    const std::vector<int64_t> &input_x) {
  auto old_shape = old_tensor_info->old_shape;
  auto old_strides = old_tensor_info->old_strides;
  auto old_storage_offset = old_tensor_info->old_offset;
  if (!BroadcastToCheck(prim_name, old_shape, input_x)) {
    return {};
  }
  int64_t ndim = SizeToInt(input_x.size());
  int64_t tensor_ndim = SizeToInt(old_shape.size());
  std::vector<int64_t> new_strides(ndim);
  if (tensor_ndim == 0) {
    auto new_storage_info =
      std::make_shared<TensorStorageInfo>(input_x, new_strides, old_storage_offset, old_tensor_info->ori_shape,
                                          old_tensor_info->ori_strides, IsContiguous(input_x, new_strides));
    return {new_storage_info};
  }
  std::vector<int64_t> new_shape(ndim);
  for (int64_t i = ndim - 1; i >= 0; --i) {
    int64_t offset = ndim - 1 - i;
    int64_t dim = tensor_ndim - 1 - offset;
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
  auto new_storage_info =
    std::make_shared<TensorStorageInfo>(new_shape, new_strides, old_storage_offset, old_tensor_info->ori_shape,
                                        old_tensor_info->ori_strides, IsContiguous(new_shape, new_strides));
  return {new_storage_info};
}

}  // namespace ops
}  // namespace mindspore
