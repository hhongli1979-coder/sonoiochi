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

#include "ops/ops_func_impl/topk.h"

#include <vector>
#include <memory>
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/shape_utils.h"
#include "utils/log_adapter.h"
#include "ir/primitive.h"
#include "abstract/dshape.h"
#include "base/base.h"

namespace mindspore::ops {
BaseShapePtr TopKFuncImpl::InferShape(const PrimitivePtr &primitive,
                                      const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  auto base_shape = input_args[kInputIndex0]->GetShape();
  MS_EXCEPTION_IF_NULL(base_shape);
  auto x_shape = base_shape->GetShapeVector();

  if (IsDynamicRank(x_shape)) {
    abstract::BaseShapePtrList out_shapes = {
      std::make_shared<abstract::TensorShape>(abstract::TensorShape::kShapeRankAny),
      std::make_shared<abstract::TensorShape>(abstract::TensorShape::kShapeRankAny)};
    return std::make_shared<abstract::TupleShape>(out_shapes);
  }

  MS_EXCEPTION_IF_NULL(input_args[kInputIndex1]);
  auto k_value = input_args[kInputIndex1]->GetValue();
  auto k_res = GetScalarValue<int64_t>(k_value);
  if (!k_res.has_value()) {
    if (!x_shape.empty()) {
      x_shape[x_shape.size() - 1] = abstract::TensorShape::kShapeDimAny;
    }
  } else {
    auto k = k_res.value();
    auto limit = x_shape.empty() ? 1 : x_shape[x_shape.size() - 1];
    if (limit > 0) {
      MS_CHECK_VALUE(0 < k && k <= limit,
                     CheckAndConvertUtils::FormatCheckInRangeMsg("rank of k", k, kIncludeRight, {0, limit}, primitive));
    }
    if (!x_shape.empty()) {
      x_shape[x_shape.size() - 1] = k;
    }
  }

  abstract::AbstractBasePtrList out_shapes = {std::make_shared<abstract::TensorShape>(x_shape),
                                              std::make_shared<abstract::TensorShape>(x_shape)};
  return std::make_shared<abstract::TupleShape>(out_shapes);
}

TypePtr TopKFuncImpl::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  auto input_type = input_args[kInputIndex0]->GetType();
  MS_EXCEPTION_IF_NULL(input_type);
  return std::make_shared<Tuple>(std::vector<TypePtr>{input_type->Clone(), std::make_shared<TensorType>(kInt32)});
}
}  // namespace mindspore::ops
