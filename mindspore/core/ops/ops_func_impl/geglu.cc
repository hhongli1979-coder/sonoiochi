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
#include "ops/ops_func_impl/geglu.h"
#include <memory> 
#include <set>
#include <utility>
#include "abstract/dshape.h"
#include "ops/op_name.h"
#include "utils/check_convert_utils.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr GeGluFuncImpl::InferShape(const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  const auto &prim_name = primitive->name();
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  auto x_shape_ptr = input_args[kInputIndex0]->GetShape();
  MS_EXCEPTION_IF_NULL(x_shape_ptr);
  // Get input tensor shape.
  const auto &x_shape = x_shape_ptr->GetShapeVector();
  auto dim_ptr = input_args[kInputIndex1]->GetValue();
  auto dim_opt = GetScalarValue<int64_t>(dim_ptr);
  auto approximate_ptr = input_args[kInputIndex2]->GetValue();
  auto approximate_opt = GetScalarValue<int64_t>(approximate_ptr);
  auto activate_left_ptr = input_args[kInputIndex3]->GetValue();
  auto activate_left_opt = GetScalarValue<bool>(activate_left_ptr);
  std::vector<BaseShapePtr> shapes_list;
  if (!dim_opt.has_value() || IsDynamicRank(x_shape)) {
    auto any_shape =
      std::make_shared<abstract::TensorShape>(std::vector<int64_t>{abstract::TensorShape::kShapeRankAny});
    shapes_list = {any_shape, any_shape};
    return std::make_shared<abstract::TupleShape>(shapes_list);
  }
  if (!approximate_opt.has_value() || !activate_left_opt.has_value()) {
    MS_LOG(EXCEPTION) << "For [" << prim_name << "] , 'approximate' and 'activate_left' must have valid value.";
  }
  primitive->set_attr("dim", MakeValue(dim_opt.value()));
  primitive->set_attr("approximate", MakeValue(approximate_opt.value()));
  primitive->set_attr("activate_left", MakeValue(activate_left_opt.value()));

  const auto x_rank = SizeToLong(x_shape.size());
  auto dim = dim_opt.value();
  if (x_rank == 0) {
    shapes_list = {x_shape_ptr->Clone(), x_shape_ptr->Clone()};
    return std::make_shared<abstract::TupleShape>(shapes_list);
  }
  // when input_rank > 0, the value of dim must be between `-rank` and `rank-1`;
  MS_CHECK_VALUE(dim >= -x_rank && dim <= x_rank - 1, CheckAndConvertUtils::FormatCheckInRangeMsg(
                                                        "dim", dim, kIncludeBoth, {-x_rank, x_rank - 1}, primitive));
  if (dim < 0) {
    dim += x_rank;
  }
  if ((!x_shape_ptr->IsDynamic()) && (x_shape[dim] % 2 != 0)) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', x_shape[" << dim << "] must be divisible by 2, but got "
                             << x_shape[dim];
  }
  auto out_shape = x_shape;
  if (!x_shape_ptr->IsDynamic() || out_shape[dim] > 0) {
    out_shape[dim] = x_shape[dim] / 2;
  }
  auto out_shape_ptr = std::make_shared<abstract::TensorShape>(out_shape);
  shapes_list = { out_shape_ptr, out_shape_ptr };
  return std::make_shared<abstract::TupleShape>(std::move(shapes_list));
}

TypePtr GeGluFuncImpl::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  const auto &prim_name = primitive->name();
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  auto x_type = input_args[kInputIndex0]->GetType();
  MS_EXCEPTION_IF_NULL(x_type);
  const std::set<TypePtr> valid_types = {kBFloat16, kFloat16, kFloat32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_type, valid_types, prim_name);
  std::vector<TypePtr> types_list;
  types_list = {x_type, x_type};
  return std::make_shared<Tuple>(types_list);
}
}  // namespace ops
}  // namespace mindspore
