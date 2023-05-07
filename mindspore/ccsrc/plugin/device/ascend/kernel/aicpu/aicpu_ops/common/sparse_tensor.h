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

#ifndef AICPU_OPS_COMMON_SPARSE_TENSOR_H
#define AICPU_OPS_COMMON_SPARSE_TENSOR_H

#include "group_iterator.h"
#include "types.h"

namespace aicpu {
class SparseTensor {
 public:
  SparseTensor() = default;
  static uint32_t Create(Tensor_t ix, Tensor_t vals, std::vector<int64_t> shape, std::vector<int64_t> order,
                         SparseTensor *result) {
    if (ix.shape().dim_size(0) != vals.shape().dim_size(0)) {
      AICPU_LOGE("ix dim_size_0: %d != vals dim_size_0: %d", ix.shape().dim_size(0), vals.shape().dim_size(0));
      return kAicpuKernelStateInternalError;
    }
    auto dims = ix.dim_size(1);
    if (order.size() != static_cast<size_t>(dims)) {
      AICPU_LOGE("order.size() :%d != dims: %d", order.size(), dims);
      return kAicpuKernelStateInternalError;
    }
    if (shape.size() != static_cast<size_t>(dims)) {
      AICPU_LOGE("shape.size() :%d != dims: %d", shape.size(), dims);
      return kAicpuKernelStateInternalError;
    }

    result->ix_ = std::move(ix);
    result->vals_ = std::move(vals);
    result->shape_.assign(shape.begin(), shape.end());
    result->order_.assign(order.begin(), order.end());
    result->dims_ = dims;
    return 0;
  }
  GroupIterable group(const std::vector<int64_t> &group_ix) const {
    if (group_ix.size() > static_cast<size_t>(dims_)) {
      AICPU_LOGW("grop_ix.size:%d > dims_:%d", group_ix.size(), dims_);
    }
    return GroupIterable(ix_, vals_, dims_, group_ix);
  }

 private:
  Tensor_t ix_;
  Tensor_t vals_;
  std::vector<int64_t> shape_;
  std::vector<int64_t> order_;
  int dims_;
};
}  // namespace aicpu
#endif  // AICPU_OPS_COMMON_SPARSE_TENSOR_H
