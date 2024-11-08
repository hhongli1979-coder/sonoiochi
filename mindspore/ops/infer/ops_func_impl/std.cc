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
#include "infer/ops_func_impl/std.h"
#include <utility>
#include <memory>
#include "infer/ops_func_impl/reduce_arithmetic.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "ir/dtype.h"
#include "mindspore/ops/op_def/op_name.h"
#include "utils/check_convert_utils.h"
#include "ops/ops_func_impl/simple_infer.h"

namespace mindspore {
namespace ops {

ShapeArray StdFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  MS_LOG(DEBUG) << "Run ReduceExtandGeneralInferShape_" << primitive->name() << " start";
  const auto &input = input_infos[kInputIndex0];
  const auto input_shape = input->GetShape();
  const auto input_shape_size = input_shape.size();

  const auto keep_dims_opt = input_infos[kInputIndex3]->GetScalarValue<bool>();
  if (MS_UNLIKELY(!keep_dims_opt.has_value())) {
    return ShapeArray{ShapeVector({abstract::Shape::kShapeRankAny})};
  }
  const auto keepdim = keep_dims_opt.value();

  const auto &dim = input_infos[kInputIndex1];
  // If dim is None
  if (dim->IsNone()) {
    return keepdim ? ShapeArray{ShapeVector(input_shape_size, 1)} : ShapeArray{ShapeVector({})};
  }

  const auto &axis_opt = dim->GetArrayValue<int64_t>();
  const auto axis_size = axis_opt->size();
  if (axis_opt.has_value()) {
    // If dim is empty tuple and keepdim is False, return a zero-dimensional Tensor
    if (axis_size == 0 && !keepdim) {
      return ShapeArray{ShapeVector({})};
    }
  }

  if (input->IsDynamicRank()) {
    return {input_shape};
  }
  if (!axis_opt.has_value()) {
    // If dim is dynamic.
    return keepdim ? ShapeArray{ShapeVector(input_shape_size, -1)}
                   : ShapeArray{ShapeVector({abstract::Shape::kShapeRankAny})};
  }

  const auto axis_array = axis_opt.value();
  // All values of the dim are known.
  if (!axis_array.HasUnknownValue()) {
    std::vector<int64_t> axis_vector = axis_array.ToVector();
    std::vector<int64_t> real_axis_vector;
    (void)std::transform(
      axis_vector.begin(), axis_vector.end(), std::back_inserter(real_axis_vector),
      [&input_shape_size, &primitive](const int64_t &dim) { return CalRealAixs(dim, input_shape_size, primitive); });
    auto out_shape = ReduceFuncCalShapeInferImpl(primitive, input_shape, real_axis_vector, keepdim);
    return {out_shape};
  }

  // If the dim has unknown value, the reduction position will be any of the input dimensions.
  if (!keepdim) {
    MS_CHECK_VALUE(input_shape_size >= axis_size,
                   CheckAndConvertUtils::FormatCheckInRangeMsg("dim size", axis_size, kIncludeLeft,
                                                               {0, input_shape_size}, primitive));
    return ShapeArray{ShapeVector(input_shape_size - axis_size, -1)};
  }
  auto out_shape = ShapeVector(input_shape_size, -1);
  for (size_t i = 0; i < axis_array.size(); ++i) {
    if (!axis_array.IsValueUnknown(i)) {
      auto axis_i = CalRealAixs(axis_array[i], input_shape_size, primitive);
      out_shape[axis_i] = 1;
    }
  }
  MS_LOG(DEBUG) << "Run ReduceExtandGeneralInferShape_" << primitive->name() << " end";
  return {out_shape};
}

std::vector<TypeId> StdFuncImpl::InferType(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  return {input_infos[kInputIndex0]->GetType()};
}
}  // namespace ops
}  // namespace mindspore
