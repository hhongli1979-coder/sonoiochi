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

#include "ops/ops_func_impl/dropout3d.h"
#include "utils/check_convert_utils.h"
#include "ops/op_utils.h"
#include "abstract/dshape.h"
#include "ops/op_name.h"
#include "utils/shape_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr Dropout3DFuncImpl::InferShape(const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  BaseShapePtr base_shape = input_args[kInputIndex0]->GetShape();
  MS_EXCEPTION_IF_NULL(base_shape);
  auto x_shape = base_shape->GetShapeVector();
  if (IsDynamicRank(x_shape)) {
    abstract::ShapePtr out_shape = std::make_shared<abstract::Shape>(
      std::vector<int64_t>{abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny,
                           abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny});
    return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{out_shape, out_shape});
  }
  const int64_t kValidDimSize = 5;
  MS_CHECK_VALUE(SizeToLong(x_shape.size()) == kValidDimSize,
                 CheckAndConvertUtils::FormatCheckIntegerMsg("dimension of Dropout3D input", SizeToLong(x_shape.size()),
                                                             kEqual, kValidDimSize, primitive));
  return std::make_shared<abstract::TupleShape>(
    std::vector<abstract::BaseShapePtr>{base_shape->Clone(), base_shape->Clone()});
}

TypePtr Dropout3DFuncImpl::InferType(const PrimitivePtr &primitive,
                                     const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  auto x_type = input_args[kInputIndex0]->GetType();
  return std::make_shared<Tuple>(std::vector<TypePtr>{x_type->Clone(), kBool});
}

int32_t Dropout3DFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex1]);
  auto keep_prob_value = input_args[kInputIndex1]->GetValue();
  auto keep_prob = GetValue<float>(keep_prob_value);
  MS_CHECK_VALUE(
    0.0 <= keep_prob && keep_prob <= 1.0,
    CheckAndConvertUtils::FormatCheckInRangeMsg("value of 'keep_prob'", keep_prob, kIncludeBoth, {0, 1}, primitive));
  return OP_CHECK_SUCCESS;
}

}  // namespace ops
}  // namespace mindspore
