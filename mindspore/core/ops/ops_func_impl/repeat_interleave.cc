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

#include "ops/ops_func_impl/repeat_interleave.h"
#include <utility>
#include <memory>
#include "ops/op_utils.h"
#include "mindspore/ccsrc/include/common/utils/convert_utils.h"
#include "utils/check_convert_utils.h"
#include "ops/ops_func_impl/simple_infer.h"

namespace mindspore {
namespace ops {
BaseShapePtr RepeatInterleaveFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                  const std::vector<AbstractBasePtr> &input_args) const {
  auto x_base_shape = input_args[kInputIndex0]->GetShape();
  auto x_shape = x_base_shape->GetShapeVector();
  if (MS_UNLIKELY(IsDynamicRank(x_shape))) {
    return std::make_shared<abstract::TensorShape>(ShapeVector{abstract::TensorShape::kShapeRankAny});
  }

  auto axis_arg = input_args[kInputIndex2]->GetValue();
  auto axis = GetScalarValue<int64_t>(axis_arg).value();

  int64_t calc_output_size = abstract::Shape::kShapeDimAny;
  auto repeats_v = GetArrayValue<int32_t>(input_args[kInputIndex1]);
  if (repeats_v.has_value()) {
    const auto &repeats_val = repeats_v.value();
    if (!repeats_val.HasUnknownValue() && x_shape[axis] != abstract::Shape::kShapeDimAny) {
      if (repeats_v->size() == 1) {
        calc_output_size = x_shape[axis] * repeats_val[0];
      } else if (repeats_v->size() == (size_t)x_shape[axis]) {
        calc_output_size = 0;
        for (size_t i = 0; i < repeats_v->size(); ++i) calc_output_size += repeats_val[i];
      }
    }
  }

  auto inferred_shape = std::vector<int64_t>(x_shape);
  inferred_shape[axis] = calc_output_size;
  return std::make_shared<abstract::TensorShape>(inferred_shape);
}

ShapeArray RepeatInterleaveFuncImpl::InferShape(const PrimitivePtr &primitive, const ValuePtrList &input_values) const {
  const auto &x_tensor = input_values[kInputIndex0]->cast<tensor::BaseTensorPtr>();
  MS_EXCEPTION_IF_NULL(x_tensor);
  const auto x_shape = x_tensor->shape();
  if (MS_UNLIKELY(IsDynamicRank(x_shape))) {
    return ShapeArray{ShapeVector{abstract::TensorShape::kShapeRankAny},};
  }
  auto axis_arg = input_values[kInputIndex2];
  auto axis = GetScalarValue<int64_t>(axis_arg).value();

  int64_t calc_output_size = abstract::Shape::kShapeDimAny;
  auto repeats_v = GetArrayValue<int32_t>(input_values[kInputIndex1]);
  if (repeats_v.has_value()) {
    const auto &repeats_val = repeats_v.value();
    if (!repeats_val.HasUnknownValue() && x_shape[axis] != abstract::Shape::kShapeDimAny) {
      if (repeats_v->size() == 1) {
        calc_output_size = x_shape[axis] * repeats_val[0];
      } else if (repeats_v->size() == (size_t)x_shape[axis]) {
        calc_output_size = 0;
        for (size_t i = 0; i < repeats_v->size(); ++i) calc_output_size += repeats_val[i];
      }
    }
  }

  auto inferred_shape = std::vector<int64_t>(x_shape);
  inferred_shape[axis] = calc_output_size;
  return ShapeArray{inferred_shape,};
}

TypePtr RepeatInterleaveFuncImpl::InferType(const PrimitivePtr &primitive,
                                            const std::vector<AbstractBasePtr> &input_args) const {
  return input_args[kIndex0]->GetType();
}

TypePtrList RepeatInterleaveFuncImpl::InferType(const PrimitivePtr &primitive, const ValuePtrList &input_values) const {
  const auto &x_tensor = input_values[kInputIndex0]->cast<tensor::BaseTensorPtr>();
  MS_EXCEPTION_IF_NULL(x_tensor);
  const auto &input_x_type = x_tensor->Dtype();
  TypePtrList type_ptr_list{input_x_type};
  return type_ptr_list;
}
REGISTER_SIMPLE_INFER ( kNameRepeatInterleave ,  RepeatInterleaveFuncImpl )
}  // namespace ops
}  // namespace mindspore
