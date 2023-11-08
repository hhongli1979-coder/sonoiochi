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

#include "ops/ops_func_impl/tensor_scatter_arithmetic.h"
#include "abstract/dshape.h"
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"

namespace mindspore {
namespace ops {
namespace {
bool CheckShape(const std::vector<int64_t> &updates_shape, const std::vector<int64_t> &check_shape) {
  if (updates_shape.size() != check_shape.size()) {
    return false;
  }
  for (size_t i = 0; i < updates_shape.size(); ++i) {
    if (updates_shape[i] == abstract::TensorShape::kShapeDimAny ||
        check_shape[i] == abstract::TensorShape::kShapeDimAny) {
      continue;
    }
    if (updates_shape[i] != check_shape[i]) {
      return false;
    }
  }
  return true;
}
}  // namespace

BaseShapePtr TensorScatterArithMeticFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                         const std::vector<AbstractBasePtr> &input_args) const {
  auto prim_name = primitive->name();
  auto x_shape_ptr = input_args[kInputIndex0]->GetShape();
  auto x_shape = x_shape_ptr->GetShapeVector();

  auto indices_shape_ptr = input_args[kInputIndex1]->GetShape();
  auto indices_shape = indices_shape_ptr->GetShapeVector();

  auto updates_shape_ptr = input_args[kInputIndex2]->GetShape();
  auto updates_shape = updates_shape_ptr->GetShapeVector();

  if (IsDynamicRank(x_shape) || IsDynamicRank(indices_shape) || IsDynamicRank(updates_shape)) {
    return x_shape_ptr->Clone();
  }

  MS_CHECK_VALUE(indices_shape.size() >= 2,
                 CheckAndConvertUtils::FormatCheckIntegerMsg("indices' rank", SizeToLong(indices_shape.size()),
                                                             kGreaterEqual, 2, primitive));
  auto last_dim = indices_shape.back();
  if (last_dim != abstract::TensorShape::kShapeDimAny) {
    if (last_dim > SizeToLong(x_shape.size())) {
      MS_EXCEPTION(ValueError) << "For " << prim_name << ", the last dimension of 'indices' must be less than or equal "
                               << " to the dimension of 'input_x', but got the last dimension of 'indices': "
                               << last_dim << " and the dimension of 'input_x': " << x_shape.size();
    }
    indices_shape.pop_back();
    indices_shape.insert(indices_shape.end(), x_shape.begin() + last_dim, x_shape.end());
    if (!CheckShape(updates_shape, indices_shape)) {
      MS_EXCEPTION(ValueError) << "For " << prim_name << ", "
                               << "updates_shape = indices_shape[:-1] + x_shape[indices_shape[-1]:], but got x_shape: "
                               << x_shape_ptr->ToString() << ", indices_shape: " << indices_shape_ptr->ToString()
                               << ", updates_shape: " << updates_shape_ptr->ToString() << ".";
    }
  }

  return x_shape_ptr->Clone();
}

TypePtr TensorScatterArithMeticFuncImpl::InferType(const PrimitivePtr &primitive,
                                                   const std::vector<AbstractBasePtr> &input_args) const {
  auto x_type = input_args.at(kInputIndex0)->GetType();
  return x_type->Clone();
}
}  // namespace ops
}  // namespace mindspore
