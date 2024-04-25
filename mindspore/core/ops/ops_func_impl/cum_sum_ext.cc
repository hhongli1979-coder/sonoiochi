
//mindspore/core/ops/ops_func_impl/cum_sum_ext.cc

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

#include "ops/ops_func_impl/cum_sum_ext.h"
#include <set>
#include "utils/check_convert_utils.h"
#include "ops/op_utils.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace ops {
BaseShapePtr CumSumExtFuncImpl::InferShape(const PrimitivePtr &primitive,
                                        const std::vector<AbstractBasePtr> &input_args) const {
  auto x_shape = input_args[kIndex0]->GetShape();
  if (x_shape->IsDynamic()) {
    return x_shape->cast<abstract::ShapePtr>();
  }
  auto x_shape_vec = x_shape->GetShapeVector();
  if (IsDynamicRank(x_shape_vec)) {
    return std::make_shared<abstract::Shape>(std::vector<int64_t>{abstract::Shape::kShapeRankAny});
  }
  auto rank = SizeToLong(x_shape_vec.size());
  (void)CheckAndConvertUtils::CheckInteger("rank of 'x'", rank, kGreaterThan, 0, primitive->name());
  auto axis = input_args[kIndex1]->GetValue();
  auto axis_opt = GetScalarValue<int64_t>(axis);
  if (axis_opt.has_value()) {
    auto axis_value = axis_opt.value();
    MS_CHECK_VALUE(
      axis_value >= -rank && axis_value < rank,
      CheckAndConvertUtils::FormatCheckInRangeMsg("axis", axis_value, kIncludeLeft, {-rank, rank}, primitive));
  }
  return std::make_shared<abstract::TensorShape>(x_shape_vec);
}

TypePtr CumSumExtFuncImpl::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  auto prim_name = primitive->name();
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  bool is_ascend = (context->get_param<std::string>(MS_CTX_DEVICE_TARGET) == kAscendDevice);
  std::set<TypePtr> valid_x_types;
  if (is_ascend) {
    valid_x_types = {kInt8, kUInt8, kInt32, kFloat16, kFloat32, kFloat64};
  } else {
    valid_x_types = common_valid_types_with_complex;
  }

  TypePtr dst_type{nullptr};
  if (input_args[kInputIndex2]->GetType()->isa<TypeNone>()) {
    dst_type = input_args[kInputIndex0]->GetType();
  } else {
    auto dtype_value = GetScalarValue<int64_t>(input_args[kInputIndex2]->GetValue());
    MS_CHECK_VALUE(dtype_value.has_value(),
                   CheckAndConvertUtils::FormatCommMsg("For primitive[", prim_name,
                                                       "], the `dtype` should has valid value for static type."));
    dst_type = TypeIdToType(static_cast<TypeId>(dtype_value.value()));
  }

  (void)CheckAndConvertUtils::CheckTypeValid("type", dst_type, valid_x_types, prim_name);
  auto axis_type = input_args[kInputIndex1]->GetType();
  const std::set<TypePtr> valid_axis_types = {kInt32, kInt64};
  (void)CheckAndConvertUtils::CheckTypeValid("axis", axis_type, valid_axis_types, prim_name);
  return dst_type->Clone();
}
}  // namespace ops
}  // namespace mindspore
