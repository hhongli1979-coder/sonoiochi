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

#include "ops/ops_func_impl/dropout.h"
#include <set>
#include "utils/check_convert_utils.h"
#include "ops/op_utils.h"
#include "abstract/dshape.h"
#include "ops/op_name.h"
#include "utils/shape_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr DropoutFuncImpl::InferShape(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  BaseShapePtr base_shape = input_args[kInputIndex0]->GetShape();
  MS_EXCEPTION_IF_NULL(base_shape);
  auto x_shape = base_shape->GetShapeVector();
  const int64_t min_dim = 1;
  MS_CHECK_VALUE(SizeToLong(x_shape.size()) >= min_dim,
                 CheckAndConvertUtils::FormatCheckIntegerMsg("dimension of Dropout input", SizeToLong(x_shape.size()),
                                                             kGreaterEqual, min_dim, primitive));
  return std::make_shared<abstract::TupleShape>(
    std::vector<abstract::BaseShapePtr>{base_shape->Clone(), base_shape->Clone()});
}

TypePtr DropoutFuncImpl::InferType(const PrimitivePtr &primitive,
                                   const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  auto prim_name = primitive->name();
  auto x_type = input_args[kInputIndex0]->GetType();
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32, kFloat64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_type, valid_types, prim_name);
  return std::make_shared<Tuple>(std::vector<TypePtr>{x_type->Clone(), x_type->Clone()});
}

int32_t DropoutFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex1]);
  auto keep_prob_value = input_args[kInputIndex1]->GetValue();
  auto keep_prob = GetValue<float>(keep_prob_value);
  MS_CHECK_VALUE(
    0.0 < keep_prob && keep_prob <= 1.0,
    CheckAndConvertUtils::FormatCheckInRangeMsg("value of 'keep_prob'", keep_prob, kIncludeRight, {0, 1}, primitive));
  return OP_CHECK_SUCCESS;
}

}  // namespace ops
}  // namespace mindspore
