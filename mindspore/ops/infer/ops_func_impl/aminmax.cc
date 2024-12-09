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
#include "infer/ops_func_impl/aminmax.h"
#include <memory>
#include "utils/check_convert_utils.h"
#include "infer/ops_func_impl/reduce_arithmetic.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "mindspore/ccsrc/include/common/utils/utils.h"

namespace mindspore {
namespace ops {
namespace {
ShapeArray AminmaxInferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) {
  MS_LOG(DEBUG) << "Run AminmaxInferShape" << primitive->name() << " start";
  const auto &input = input_infos[kInputIndex0];
  const auto input_shape = input->GetShape();
  const auto input_shape_size = input_shape.size();

  const auto keepdim_opt = input_infos[kInputIndex2]->GetScalarValue<bool>();
  if (MS_UNLIKELY(!keepdim_opt.has_value())) {
    return ShapeArray{ShapeVector({abstract::Shape::kShapeRankAny}), ShapeVector({abstract::Shape::kShapeRankAny})};
  }
  const auto keepdim = keepdim_opt.value();

  const auto &dim = input_infos[kInputIndex1];
  // If dim is None
  if (dim->IsNone()) {
    return keepdim ? ShapeArray{ShapeVector(input_shape_size, 1), ShapeVector(input_shape_size, 1)}
                   : ShapeArray{ShapeVector({}), ShapeVector({})};
  }

  const auto &dim_opt = input_infos[kInputIndex1]->GetScalarValue<int64_t>();
  if (input->IsDynamicRank()) {
    return {input_shape, input_shape};
  }
  if (!dim_opt.has_value()) {
    // If dim is dynamic.
    return keepdim
             ? ShapeArray{ShapeVector(input_shape_size, -1), ShapeVector(input_shape_size, -1)}
             : ShapeArray{ShapeVector({abstract::Shape::kShapeRankAny}), ShapeVector({abstract::Shape::kShapeRankAny})};
  }

  const auto dim_value = dim_opt.value();
  auto dim_i = CalRealAixs(dim_value, input_shape_size, primitive);
  auto out_shape = ReduceFuncCalShapeInferImpl(primitive, input_shape, {dim_i}, keepdim);

  MS_LOG(DEBUG) << "Run AminmaxInferShape" << primitive->name() << " end";
  return {out_shape, out_shape};
}
}  // namespace

ShapeArray AminmaxFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  return AminmaxInferShape(primitive, input_infos);
}

std::vector<TypeId> AminmaxFuncImpl::InferType(const PrimitivePtr &primitive,
                                               const InferInfoPtrList &input_infos) const {
  const auto &input_type = input_infos[kInputIndex0]->GetType();
  return {input_type, input_type};
}
}  // namespace ops
}  // namespace mindspore
