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

#include "ops/ops_func_impl/arg_min_max_with_value.h"
#include <utility>
#include <memory>
#include "ops/op_utils.h"
#include "ir/dtype.h"
#include "ops/op_name.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
abstract::TupleShapePtr ArgMinMaxWithValueInferShape(const PrimitivePtr &primitive,
                                                     const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  MS_EXCEPTION_IF_NULL(input_args[0]);
  auto op_name = primitive->name();
  auto x_shape_ptr = input_args[0]->GetShape();
  auto x_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(x_shape_ptr);
  auto x_shape = x_shape_map[kShape];
  auto axis_value = input_args[kInputIndex1]->GetValue();
  auto axis_array_opt = GetScalarValue<int64_t>(axis_value);
  auto keep_dims_value = input_args[kInputIndex2]->GetValue();
  auto keep_dims_opt = GetScalarValue<bool>(keep_dims_value);
  auto rank_any_ptr = std::make_shared<abstract::Shape>(ShapeVector({abstract::Shape::kShapeRankAny}));
  auto rank_any_tuple_ptr =
    std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{rank_any_ptr, rank_any_ptr});

  if (MS_UNLIKELY(!keep_dims_opt.has_value()) || IsDynamicRank(x_shape)) {
    return rank_any_tuple_ptr;
  }

  auto keep_dims = keep_dims_opt.value();
  if (!axis_array_opt.has_value()) {
    auto dim_any_ptr = std::make_shared<abstract::Shape>(ShapeVector(x_shape.size(), -1));
    // axis is dynamic.
    return keep_dims
             ? std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{dim_any_ptr, dim_any_ptr})
             : rank_any_tuple_ptr;
  }

  auto axis = axis_array_opt.value();
  auto x_rank = static_cast<int64_t>(x_shape.size());
  if (x_rank == 0) {
    if (axis != -1 && axis != 0) {
      MS_EXCEPTION(ValueError) << "For " << op_name << " with 0d input tensor, axis must be one of 0 or -1, but got "
                               << axis << ".";
    }
    return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{x_shape_ptr, x_shape_ptr});
  }

  if (axis < -x_rank || axis >= x_rank) {
    MS_EXCEPTION(ValueError) << "For " << op_name << ", axis must be in range [" << -x_rank << ", " << x_rank
                             << "), but got " << axis << ".";
  }
  if (axis < 0) {
    axis += x_rank;
  }
  if (x_shape[axis] == 0) {
    MS_EXCEPTION(ValueError) << "For " << op_name << ", the pos:" << axis
                             << " of input_x's shape can not be 0, but got " << x_shape_ptr->ToString();
  }
  // Calculate all the shapes.
  auto cal_shape = [axis, keep_dims](ShapeVector &shape, const ShapeVector &x_shape) -> void {
    (void)shape.insert(shape.end(), x_shape.begin(), x_shape.end());
    if (keep_dims) {
      shape[LongToSize(axis)] = 1;
    } else {
      (void)shape.erase(shape.begin() + axis);
    }
  };
  ShapeVector output_shape;
  cal_shape(output_shape, x_shape);

  auto index_and_value_shape = std::make_shared<abstract::Shape>(output_shape);
  return std::make_shared<abstract::TupleShape>(
    std::vector<abstract::BaseShapePtr>{index_and_value_shape, index_and_value_shape});
}
}  // namespace ops
}  // namespace mindspore
