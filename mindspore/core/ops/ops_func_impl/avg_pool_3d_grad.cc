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

#include <vector>
#include <memory>
#include <utility>
#include "utils/check_convert_utils.h"
#include "utils/ms_context.h"
#include "ops/op_utils.h"
#include "abstract/dshape.h"

namespace mindspore {
namespace ops {
BaseShapePtr AvgPool3DGradFuncImpl::InferShape(const PrimitivePtr &primitive,
                                               const std::vector<AbstractBasePtr> &input_args) const {
  auto origin_input_shape = input_args[kInputIndex0]->GetShape();
  auto origin_input_tuple_shape = origin_input_shape->cast<abstract::TupleShapePtr>();
  auto origin_input_size_value = input_args[kInputIndex0]->GetValue();
  auto origin_input_size_opt = GetArrayValue<int64_t>(origin_input_size_value);
  if (!origin_input_size_opt.has_value() || origin_input_tuple_shape->isa<abstract::DynamicSequenceShape>()) {
    ShapeVector dyn_output{abstract::Shape::kShapeRankAny};
    return std::make_shared<abstract::Shape>(std::move(dyn_output));
  }
  auto origin_input_size = origin_input_size_opt.value();
  size_t size = origin_input_size.size();
  const size_t x_rank = 5;
  MS_CHECK_VALUE(size == x_rank, CheckAndConvertUtils::FormatCheckIntegerMsg("rank of x", SizeToLong(size), kEqual,
                                                                             SizeToLong(x_rank), primitive));
  std::vector<int64_t> out_shape{abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny,
                                 abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny,
                                 abstract::Shape::kShapeDimAny};
  for (size_t i = 0; i < size; ++i) {
    if (!origin_input_size.IsValueUnknown(i)) {
      out_shape[i] = origin_input_size[i];
    }
  }
  return std::make_shared<abstract::Shape>(std::move(out_shape));
}

TypePtr AvgPool3DGradFuncImpl::InferType(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) const {
  auto grad_type = input_args[kInputIndex1]->GetType();
  return grad_type->Clone();
}

}  // namespace ops
}  // namespace mindspore
