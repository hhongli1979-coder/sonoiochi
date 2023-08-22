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

#include "ops/ops_func_impl/avg_pool_3d_grad.h"

#include "utils/check_convert_utils.h"
#include "utils/ms_context.h"
#include "ops/op_utils.h"
#include "abstract/dshape.h"
#include "abstract/dshape.h"

namespace mindspore {
namespace ops {
BaseShapePtr AvgPool3DGradFuncImpl::InferShape(const PrimitivePtr &primitive,
                                               const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex1]);
  auto grad_shape = input_args[kInputIndex1]->GetShape();
  MS_EXCEPTION_IF_NULL(grad_shape);
  const auto &grad_shape_value = grad_shape->GetShapeVector();

  const int64_t k5DInputDims = 5;
  if (!IsDynamicRank(grad_shape_value)) {
    MS_CHECK_VALUE(grad_shape_value.size() == k5DInputDims,
                   CheckAndConvertUtils::FormatCheckIntegerMsg("rank of grad", SizeToLong(grad_shape_value.size()), kEqual,
                                                               SizeToLong(k5DInputDims), primitive));
  }
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  auto origin_input_size = GetShapeValue(primitive, input_args[kInputIndex0]);
  if (IsDynamic(origin_input_size)) {
    auto dim = abstract::Shape::kShapeDimAny;
    origin_input_size = {dim, dim, dim, dim, dim};
  }
  return std::make_shared<abstract::Shape>(origin_input_size);

  // if (!IsDynamicRank(grad_shape_value)) {
  //   ShapeVector dyn_output{abstract::Shape::kShapeRankAny};
  //   return std::make_shared<abstract::Shape>(std::move(dyn_output));
  // }

  // MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  // auto x_shape_value = input_args[kInputIndex0]->GetValue();
  // MS_EXCEPTION_IF_NULL(x_shape_value);
  // auto x_shape_opt = GetArrayValue<int64_t>(x_shape_value);
  // if (!x_shape_opt.has_value()) {
  //   ShapeVector dyn_output{batch, channel, abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny,
  //                          abstract::Shape::kShapeDimAny};
  //   return std::make_shared<abstract::Shape>(std::move(dyn_output));
  // }
  // const auto &x_shape = x_shape_opt.value();
  // MS_EXCEPTION_IF_NULL(x_shape);

  // const size_t x_rank = 5;
  // MS_CHECK_VALUE(x_shape.size() == x_rank,
  //                CheckAndConvertUtils::FormatCheckIntegerMsg("rank of grad", SizeToLong(x_shape.size()),
  //                                                            kEqual, SizeToLong(x_rank), primitive));
  // if (x_shape.HasUnknownValue()) {
  //   auto x_shape_copy = x_shape
  // }

  // return std::make_shared<abstract::Shape>(x_shape);
}

TypePtr AvgPool3DGradFuncImpl::InferType(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  auto x_type = input_args[kInputIndex0]->GetType();
  MS_EXCEPTION_IF_NULL(x_type);
  return x_type->Clone();
}

}  // namespace ops
}  // namespace mindspore
