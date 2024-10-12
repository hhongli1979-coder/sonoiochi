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
const std::set<TypeId> valid_types = {
  kNumberTypeFloat16,
  kNumberTypeFloat32,
  kNumberTypeBFloat16,
};

ShapeArray StdFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  MS_LOG(DEBUG) << "Run ReduceExtandGeneralInferShape_" << primitive->name() << " start";
  const auto &input = input_infos[kInputIndex0];
  const auto input_shape = input->GetShape();
  const auto input_shape_size = input_shape.size();
  if (input->IsDynamic()) {
    return {input_shape};
  }

  const auto keep_dims_opt = input_infos[kInputIndex3]->GetScalarValue<bool>();
  if (MS_UNLIKELY(!keep_dims_opt.has_value())) {
    return ShapeArray{ShapeVector(input_shape_size, abstract::TensorShape::kShapeDimAny)};
  }

  const auto &axis = input_infos[kInputIndex1];
  const auto keep_dims = keep_dims_opt.value();
  // If axis is None
  if (axis->IsNone()) {
    return keep_dims ? ShapeArray{ShapeVector(input_shape_size, 1)} : ShapeArray{ShapeVector({})};
  }

  const auto &axis_opt = axis->GetArrayValue<int64_t>();
  if (!axis_opt.has_value()) {
    // If axis is dynamic.
    return keep_dims ? ShapeArray{ShapeVector(input_shape_size, -1)}
                     : ShapeArray{ShapeVector(input_shape_size, abstract::TensorShape::kShapeDimAny)};
  } else {
    // If axis is empty tuple and keep_dims is False, return a zero-dimensional Tensor
    if (axis_opt->size() == 0 && !keep_dims) {
      return ShapeArray{ShapeVector({})};
    }
  }

  std::vector<int64_t> axis_vector = axis_opt.value().ToVector();
  std::vector<int64_t> real_axis_vector;
  (void)std::transform(
    axis_vector.begin(), axis_vector.end(), std::back_inserter(real_axis_vector),
    [&input_shape_size, &primitive](const int64_t &axis) { return CalRealAixs(axis, input_shape_size, primitive); });
  auto out_shape = ReduceFuncCalShapeInferImpl(primitive, input_shape, real_axis_vector, keep_dims);
  MS_LOG(DEBUG) << "Run ReduceExtandGeneralInferShape_" << primitive->name() << " end";
  return {out_shape};
}

std::vector<TypeId> StdFuncImpl::InferType(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  auto input_type = input_infos[kInputIndex0]->GetType();
  auto prim_name = primitive->name();
  (void)CheckAndConvertUtils::CheckTypeIdValid("input", input_type, valid_types, prim_name);
  return {input_type};
}
}  // namespace ops
}  // namespace mindspore
