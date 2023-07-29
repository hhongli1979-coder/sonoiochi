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
#include "pipeline/pynative/view/view_strides_calculator.h"
#include "ir/tensor.h"
#include "ir/value.h"

#include <string>

namespace mindspore::pynative {
ViewStridesCalcFactory &ViewStridesCalcFactory::GetInstance() {
  static ViewStridesCalcFactory instance{};
  return instance;
}

std::vector<int64_t> GetOriStrides(const std::vector<int64_t> &shape) {
  if (shape.empty()) {
    return {};
  }

  std::vector<int64_t> ret{1};
  int64_t strides = 1;
  for (int64_t i = shape.size() - 1; i > 0; i--) {
    strides *= shape[i];
    (void)ret.emplace(ret.begin(), strides);
  }
  return ret;
}

bool IsContiguous(const ShapeVector &shape, const std::vector<int64_t> &strides) {
  if (shape.size() == 0) {
    return true;
  }
  if (shape.size() != strides.size()) {
    MS_LOG(EXCEPTION) << "shape.size() != strides.size()";
  }
  int64_t expected_strides = 1;
  for (int64_t i = strides.size() - 1; i >= 0; i--) {
    if (expected_strides != strides[i]) {
      return false;
    }
    expected_strides *= shape[i];
  }
  return true;
}

int64_t maybe_wrap_dim(int64_t dim, int64_t dim_post_expr) {
  if (dim_post_expr * -1 <= dim && dim < dim_post_expr) {
    if (dim < 0) {
      return dim + dim_post_expr;
    }
    return dim;
  }
  MS_LOG(EXCEPTION) << "dim:" << dim << " dim_post_expr:" << dim_post_expr;
}

TensorStorageInfoPtr TransposeCalc(const PrimitivePtr &prim, const std::vector<ValuePtr> &inputs) {
  if (inputs.size() != 2) {
    MS_LOG(EXCEPTION) << "inputs is invaild, size:" << inputs.size();
  }

  if (inputs[0] == nullptr || inputs[1] == nullptr) {
    MS_LOG(EXCEPTION) << "input is null";
  }

  if (!inputs[0]->isa<tensor::Tensor>()) {
    MS_LOG(EXCEPTION) << "inputs is invaild, size:" << inputs.size();
  }

  if (!inputs[1]->isa<ValueSequence>()) {
    MS_LOG(EXCEPTION) << "inputs is invaild, size:" << inputs.size();
  }

  ShapeVector old_shape;
  std::vector<int64_t> old_strides;
  auto tensor = inputs[0]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(tensor);

  auto old_storage_info = tensor->storage_info();
  if (old_storage_info == nullptr) {
    old_shape = tensor->shape();
    old_strides = GetOriStrides(old_shape);
  } else {
    old_shape = old_storage_info->shape;
    old_strides = old_storage_info->strides;
  }

  auto dims = GetValue<std::vector<int64_t>>(inputs[1]);
  const auto ndim = old_shape.size();

  ShapeVector new_shape(ndim);
  std::vector<int64_t> new_strides(ndim);
  std::vector<bool> seen_dims(ndim, false);

  for (size_t i = 0; i < ndim; i++) {
    const auto wrap_dim = maybe_wrap_dim(dims[i], ndim);
    if (seen_dims[wrap_dim]) {
      MS_LOG(EXCEPTION) << "duplicate dims";
    }
    seen_dims[wrap_dim] = true;
    new_shape[i] = old_shape[wrap_dim];
    new_strides[i] = old_strides[wrap_dim];
  }

  bool is_contiguouts = IsContiguous(new_shape, new_strides);
  auto new_storage_info =
    std::make_shared<TensorStorageInfo>(new_shape, new_strides, old_shape, old_strides, is_contiguouts);
  return new_storage_info;
}

REG_VIEW_STRIDES_CALC_FUN(Transpose, TransposeCalc);
}  // namespace mindspore::pynative