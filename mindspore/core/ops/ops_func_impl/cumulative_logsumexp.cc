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
  auto x_shape = input_args[kIndex0]->GetShape();
  MS_EXCEPTION_IF_NULL(x_shape);
  auto x_shape_vec = x_shape->GetShapeVector();
  return std::make_shared<abstract::TensorShape>(x_shape_vec);
}

TypePtr CumulativeLogsumexpFuncImpl::InferType(const PrimitivePtr &primitive,
                                               const std::vector<AbstractBasePtr> &input_args) const {
  auto x_type = input_args[kInputIndex0]->GetType();
  return x_type->Clone();
}
int32_t CumulativeLogsumexpFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                                     const std::vector<AbstractBasePtr> &input_args) const {
  auto prim_name = primitive->name();
  auto x_shape = input_args[kIndex0]->GetShape();
  auto x_shape_vec = x_shape->GetShapeVector();
  if (IsDynamicRank(x_shape_vec)) {
    return OP_CHECK_RETRY;
  }
  const size_t min_dim = 1;
  int64_t x_rank = SizeToLong(x_shape_vec.size());
  (void)CheckAndConvertUtils::CheckInteger("input x rank", x_rank, kGreaterEqual, min_dim, prim_name);
  int64_t axis = 0;
  auto axis_value = input_args[kIndex1]->GetValue();
  auto axis_value_opt = GetScalarValue<int64_t>(axis_value);
  if (axis_value_opt.has_value()) {
    axis = axis_value_opt.value();
  } else {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', got 'axis' data failed.";
  }
  MS_CHECK_VALUE(-x_rank <= axis && axis < x_rank, CheckAndConvertUtils::FormatCheckInRangeMsg(
                                                     "axis value", axis, kIncludeLeft, {-x_rank, x_rank}, primitive));
  return OP_CHECK_SUCCESS;
}
}  // namespace ops
}  // namespace mindspore
