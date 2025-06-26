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
#include <vector>
#include "utils/log_adapter.h"
#include "infer/ops_func_impl/amax.h"
#include "infer/ops_func_impl/reduce_arithmetic.h"
#include "ops_utils/op_constants.h"

namespace mindspore::ops {
ShapeArray AmaxFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  auto prim_name = primitive->name();
  MS_CHECK_VALUE(input_infos.size() >= 3, 
                 CheckAndConvertUtils::FormatCheckInRangeMsg("input size", input_infos.size(), kIncludeLeft, {3, SIZE_MAX}, primitive));
  
  auto &input_x = input_infos[kIndex0];
  auto &dim = input_infos[kIndex1];
  auto &keepdim = input_infos[kIndex2];
  
  MS_EXCEPTION_IF_NULL(input_x);
  MS_EXCEPTION_IF_NULL(dim);
  MS_EXCEPTION_IF_NULL(keepdim);
  
  auto keepdim_opt = keepdim->GetScalarValue<bool>();
  if (MS_UNLIKELY(!keepdim_opt.has_value())) {
    return {ShapeVector({abstract::Shape::kShapeRankAny})};
  }
  auto keepdim_val = keepdim_opt.value();
  auto x_shape = input_x->GetShape();
  
  // If dim is None (reduce all dimensions)
  if (dim->IsNone()) {
    return {keepdim_val ? (IsDynamicRank(x_shape) ? x_shape : ShapeVector(x_shape.size(), 1)) : ShapeVector({})};
  }
  
  if (IsDynamicRank(x_shape)) {
    return {x_shape};
  }
  
  auto dim_opt = dim->GetArrayValue<int64_t>();
  if (dim_opt.has_value()) {
    // If dim is empty tuple and keepdim is False, return a zero-dimensional Tensor
    if (dim_opt->size() == 0 && !keepdim_val) {
      return {ShapeVector({})};
    }
  }
  
  if (!dim_opt.has_value()) {
    // dim is dynamic.
    return {keepdim_val ? ShapeVector(x_shape.size(), -1) : ShapeVector({abstract::Shape::kShapeRankAny})};
  }
  
  auto x_shape_size = x_shape.size();
  auto dim_array = dim_opt.value();
  
  // All values of the dim are known.
  if (!dim_array.HasUnknownValue()) {
    std::vector<int64_t> dim_vec = dim_array.ToVector();
    std::vector<int64_t> real_dim_vec;
    (void)std::transform(
      dim_vec.begin(), dim_vec.end(), std::back_inserter(real_dim_vec),
      [&x_shape_size, &primitive](const int64_t &axis) { return CalRealAixs(axis, x_shape_size, primitive); });
    auto out_shape = ReduceFuncCalShapeInferImpl(primitive, x_shape, real_dim_vec, keepdim_val);
    return {out_shape};
  }
  
  // If the dim has unknown value, the reduction position will be any of the input dimensions.
  if (!keepdim_val) {
    MS_CHECK_VALUE(x_shape.size() >= dim_opt->size(),
                   CheckAndConvertUtils::FormatCheckInRangeMsg("dim size", dim_opt->size(), kIncludeLeft,
                                                               {0, x_shape.size()}, primitive));
    return {ShapeVector(x_shape.size() - dim_opt->size(), -1)};
  }
  
  auto out_shape = ShapeVector(x_shape.size(), -1);
  for (size_t i = 0; i < dim_array.size(); ++i) {
    if (!dim_array.IsValueUnknown(i)) {
      auto axis = CalRealAixs(dim_array[i], x_shape_size, primitive);
      out_shape[axis] = 1;
    }
  }
  return {out_shape};
}

std::vector<TypeId> AmaxFuncImpl::InferType(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  return {input_infos[kIndex0]->GetType()};
}
}  // namespace mindspore::ops 