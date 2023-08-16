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

#include "ops/ops_func_impl/trace_grad.h"

#include <vector>
#include <memory>
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/shape_utils.h"
#include "utils/log_adapter.h"
#include "ir/primitive.h"
#include "abstract/dshape.h"
#include "base/base.h"

namespace mindspore::ops {
BaseShapePtr TraceGradFuncImpl::InferShape(const PrimitivePtr &, const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  auto y_grad_base_shape = input_args[kInputIndex0]->GetShape();
  MS_EXCEPTION_IF_NULL(y_grad_base_shape);
  const auto &y_grad_shape = y_grad_base_shape->GetShapeVector();
  // For shape of y_grad, only (), (-1), (-2) is valid!
  if (!y_grad_shape.empty() && !IsDynamic(y_grad_shape)) {
    MS_LOG(EXCEPTION)
      << "For Primitive[TraceGrad], the shape of y_grad should be empty, one dim dynamic or dynamic rank, but got "
      << y_grad_shape;
  }

  MS_EXCEPTION_IF_NULL(input_args[kInputIndex1]);
  auto x_base_shape = input_args[kInputIndex1]->GetShape();
  MS_EXCEPTION_IF_NULL(x_base_shape);
  const auto &x_shape_shape = x_base_shape->GetShapeVector();
  const size_t kTraceGradXRank = 2;
  // For shape of x_shape, only (2), (-1), (-2) is valid!
  if (x_shape_shape.empty() || x_shape_shape.size() > 1 ||
      (!IsDynamic(x_shape_shape) && x_shape_shape[0] != kTraceGradXRank)) {
    MS_LOG(EXCEPTION) << "For Primitive[TraceGrad], the shape of x_shape should be " << kTraceGradXRank
                      << ", one dim dynamic or dynamic rank, but got " << x_shape_shape;
  }

  if (IsDynamic(x_shape_shape)) {
    return std::make_shared<abstract::Shape>({Shape::kShapeDimAny, Shape::kShapeDimAny});
  }

  auto x_shape_value = input_args[kInputIndex1]->GetValue();
  MS_EXCEPTION_IF_NULL(x_shape_value);
  if (!IsValueKnown(x_shape_value)) {
    return std::make_shared<abstract::Shape>({Shape::kShapeDimAny, Shape::kShapeDimAny});
  }

  auto x_shape_array = GetArrayValue<int64_t>(x_shape_value);
  ShapeVector x_shape;
  x_shape.reserve(x_shape_array.size());
  for (size_t i = 0; i < x_shape_array.size(); ++i) {
    x_shape.push_back(x_shape_array[i]);
  }
  return std::make_shared<abstract::Shape>(x_shape);
}

TypePtr TraceGradFuncImpl::InferType(const PrimitivePtr &, const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  auto y_grad_type = input_args[kInputIndex0]->GetType();
  MS_EXCEPTION_IF_NULL(y_grad_type);
  return y_grad_type->Clone();
}
}  // namespace mindspore::ops
