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

#include "ops/ops_func_impl/cumulative_logsumexp.h"
#include "utils/check_convert_utils.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr CumulativeLogsumexpFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                     const std::vector<AbstractBasePtr> &input_args) const {
  auto prim_name = primitive->name();
  MS_EXCEPTION_IF_NULL(input_args[kIndex0]);
  auto x_shape = input_args[kIndex0]->GetShape();
  MS_EXCEPTION_IF_NULL(x_shape);
  auto x_shape_vec = x_shape->GetShapeVector();
  const int64_t min_dim = 1;
  (void)CheckAndConvertUtils::CheckInteger("input x rank", SizeToLong(x_shape_vec.size()), kGreaterEqual, min_dim,
                                           prim_name);
  return x_shape->Clone();
}

TypePtr CumulativeLogsumexpFuncImpl::InferType(const PrimitivePtr &primitive,
                                               const std::vector<AbstractBasePtr> &input_args) const {
  auto prim_name = primitive->name();
  const std::set<TypePtr> valid_types = {kFloat32, kFloat16, kFloat64};
  auto x_type = input_args[kInputIndex0]->GetType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_type, valid_types, prim_name);
  const std::set<TypePtr> axis_valid_types = {kInt64, kInt32, kInt16};
  auto axis_type = input_args[kInputIndex1]->GetType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("axis", axis_type, axis_valid_types, prim_name);
  return x_type->Clone();
}
int32_t CheckValidation(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  int64_t kAxisDim = 0;
  auto axis_shape = input_args[1]->GetShape()->GetShapeVector();
  auto axis_dim = SizeToLong(axis_shape.size());
  (void)CheckAndConvertUtils::CheckInteger("axis dimension", axis_dim, kEqual, kAxisDim, primitive->name());
  return OP_CHECK_SUCCESS;
}
}  // namespace ops
}  // namespace mindspore
