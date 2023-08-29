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

#include "ops/ops_func_impl/convert_to_dynamic.h"
#include "utils/check_convert_utils.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr ConvertToDynamicFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                  const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kIndex0]);
  auto x_shape = input_args[kIndex0]->GetShape();
  auto input_shape_vec = x_shape->GetShapeVector();
  if (IsDynamic(input_shape_vec)) {
    MS_LOG(WARNING) << "It already dynamic case, input shape: " << input_shape_vec;
  }

  ShapeVector inferred_shape;
  MS_EXCEPTION_IF_NULL(input_args[kIndex1]);
  auto is_dynamic_rank_value = input_args[kIndex1]->GetValue();
  MS_EXCEPTION_IF_NULL(is_dynamic_rank_value);
  auto is_dynamic_rank = GetScalarValue<bool>(is_dynamic_rank_value);
  if (!is_dynamic_rank.has_value()) {
    inferred_shape.push_back(abstract::Shape::kShapeRankAny);
    return std::make_shared<abstract::Shape>(inferred_shape);
  }
  if (is_dynamic_rank.value()) {
    inferred_shape.push_back(abstract::Shape::kShapeRankAny);
  } else {
    if (IsDynamicRank(input_shape_vec)) {
      MS_LOG(WARNING) << "Do not convert dynamic rank to dynamic shape!";
      return std::make_shared<abstract::Shape>(input_shape_vec);
    }
    for (size_t i = 0; i < input_shape_vec.size(); i++) {
      inferred_shape.push_back(abstract::Shape::kShapeDimAny);
    }
  }
  return std::make_shared<abstract::Shape>(inferred_shape);
}

TypePtr ConvertToDynamicFuncImpl::InferType(const PrimitivePtr &primitive,
                                            const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kIndex0]);
  auto x_type = input_args[kIndex0]->GetType();
  return x_type;
}
}  // namespace ops
}  // namespace mindspore

