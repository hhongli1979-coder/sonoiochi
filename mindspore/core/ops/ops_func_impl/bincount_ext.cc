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

#include "ops/ops_func_impl/bincount_ext.h"
#include <vector>
#include <set>
#include <memory>
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr BincountExtFuncImpl::InferShape(const PrimitivePtr &primitive,
                                             const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  auto input_shape_ptr = input_args[kInputIndex0]->GetShape();
  auto input_shape = input_shape_ptr->GetShapeVector();
  // support dynamic rank
  if (IsDynamicRank(input_shape) || (!input_args[kInputIndex1]->GetType()->isa<TypeNone>() &&
                                     IsDynamicRank(input_args[kInputIndex1]->GetShape()->GetShapeVector()))) {
    return std::make_shared<abstract::Shape>(ShapeVector({abstract::Shape::kShapeRankAny}));
  }
  // support dynamic shape
  if (IsDynamic(input_shape) || (!input_args[kInputIndex1]->GetType()->isa<TypeNone>() &&
                                 IsDynamic(input_args[kInputIndex1]->GetShape()->GetShapeVector()))) {
    return std::make_shared<abstract::Shape>(ShapeVector({abstract::Shape::kShapeDimAny}));
  }
  ShapeVector output_shape = input_shape;
  int64_t min_length = input_args[kInputIndex2]->BuildValue()->cast<Int64ImmPtr>()->value();
  output_shape[0] = output_shape[0] > min_length ? output_shape[0] + 1 : min_length;
  return std::make_shared<abstract::TensorShape>(output_shape);
}

TypePtr BincountExtFuncImpl::InferType(const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  const std::set<TypePtr> input_types = {kInt8, kInt16, kInt32, kInt64, kUInt8};
  auto out_type =
    CheckAndConvertUtils::CheckTypeValid("input", input_args[kInputIndex0]->GetType(), input_types, primitive->name());

  if (!input_args[kInputIndex1]->GetType()->isa<TypeNone>()) {
    const std::set<TypePtr> weight_types = {kInt8, kInt16, kInt32, kInt64, kUInt8, kBool, kFloat16, kFloat, kFloat64};
    out_type = CheckAndConvertUtils::CheckTypeValid("weight", input_args[kInputIndex1]->GetType(), weight_types,
                                                    primitive->name());
  }

  return out_type;
}
}  // namespace ops
}  // namespace mindspore
