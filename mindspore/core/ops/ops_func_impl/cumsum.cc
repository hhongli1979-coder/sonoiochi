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

#include "ops/ops_func_impl/cumsum.h"
#include <set>
#include "utils/check_convert_utils.h"
#include "ops/op_utils.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace ops {
BaseShapePtr CumSumFuncImpl::InferShape(const PrimitivePtr &primitive,
                                        const std::vector<AbstractBasePtr> &input_args) const {
  auto x_shape = input_args[kIndex0]->GetShape();
  if (x_shape->IsDynamic()) {
    return x_shape->cast<abstract::ShapePtr>();
  }
  auto x_shape_vec = x_shape->GetShapeVector();
  if (IsDynamicRank(x_shape_vec)) {
    return std::make_shared<abstract::Shape>(std::vector<int64_t>{abstract::Shape::kShapeRankAny});
  }
  auto rank = x_shape_vec.size();
  (void)CheckAndConvertUtils::CheckInteger("rank of 'x'", rank, kGreaterThan, 0, primitive->name());
  return std::make_shared<abstract::TensorShape>(x_shape_vec);
}

TypePtr CumSumFuncImpl::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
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
  auto x_type = input_args[kInputIndex0]->GetType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_type, valid_x_types, prim_name);
  auto axis_type = input_args[kInputIndex1]->GetType();
  const std::set<TypePtr> valid_axis_types = {kInt32, kInt64};
  (void)CheckAndConvertUtils::CheckTypeValid("axis", axis_type, valid_axis_types, prim_name);
  return x_type->Clone();
}

int32_t CumSumFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                        const std::vector<AbstractBasePtr> &input_args) const {
  auto prim_name = primitive->name();
  auto x_shape = input_args[kIndex0]->GetShape();
  auto x_shape_vec = x_shape->GetShapeVector();
  auto rank = SizeToLong(x_shape_vec.size());
  int64_t axis;
  if (CheckAndConvertUtils::IsTensor(input_args[kInputIndex1])) {
    auto axis_value_ptr = input_args[kInputIndex1]->GetValue();
    auto axis_type_ptr = input_args[kInputIndex1]->GetType();
    MS_EXCEPTION_IF_NULL(axis_value_ptr);
    if (IsValueKnown(axis_value_ptr)) {
      auto axis_tensor_type_ptr = axis_type_ptr->cast<TensorTypePtr>();
      MS_EXCEPTION_IF_NULL(axis_tensor_type_ptr);
      auto axis_tensor_type_id = axis_tensor_type_ptr->element()->type_id();
      if (axis_tensor_type_id == TypeId::kNumberTypeInt64) {
        auto axis_value_opt = GetScalarValue<int64_t>(axis_value_ptr);
        if (!axis_value_opt.has_value()) {
          MS_EXCEPTION(ValueError) << "For '" << prim_name << "', the 'axis' must be valid.";
        }
        axis = axis_value_opt.value();
      } else if (axis_tensor_type_id == TypeId::kNumberTypeInt32) {
        auto axis_value_opt = GetScalarValue<int32_t>(axis_value_ptr);
        if (!axis_value_opt.has_value()) {
          MS_EXCEPTION(ValueError) << "For '" << prim_name << "', the 'axis' must be valid.";
        }
        axis = axis_value_opt.value();
      } else {
        MS_LOG(EXCEPTION) << "For '" << primitive->name()
                          << "', when 'axis' is a tensor, it must have dtype int64 or int32, but got dtype:"
                          << TypeIdToString(axis_tensor_type_id) << ".";
      }
    } else {
      return OP_CHECK_RETRY;
    }
  } else if (CheckAndConvertUtils::IsScalar(input_args[kInputIndex1])) {
    std::cout << "axis type0================:" << input_args[kInputIndex1]->ToString() << std::endl;  //
    auto type = input_args[kInputIndex1]->GetType()->type_name();
    auto type1 = input_args[kInputIndex1]->GetType()->ToString();
    std::cout << "axis type0================:" << type << ", " << type1 << std::endl;  //
    auto axis_value = input_args[kInputIndex1]->GetValue();
    MS_EXCEPTION_IF_NULL(axis_value);
    if (IsValueKnown(axis_value)) {
      auto axis_opt = GetScalarValue<int64_t>(axis_value);
      if (!axis_opt.has_value()) {
        MS_EXCEPTION(ValueError) << "For '" << prim_name << "', the 'axis' must be valid.";
      }
      axis = axis_opt.value();
    } else {
      return OP_CHECK_RETRY;
    }
  } else {
    std::cout << "axis type1================:" << input_args[kInputIndex1]->ToString()
              << std::endl;  // KernelTensor(Type: Any, Value: value is null, Shape: NoShape)
    auto type = input_args[kInputIndex1]->GetType()->type_name();
    auto type1 = input_args[kInputIndex1]->GetType()->ToString();
    std::cout << "axis type1================:" << type << ", " << type1 << std::endl;  // TypeAny, Any
    MS_LOG(EXCEPTION) << "For '" << primitive->name()
                      << "', the second input type should be tensor or scalar, but got invalid abstract type:"
                      << input_args[kInputIndex1]->type_name() << ".";
    // return OP_CHECK_RETRY;
  }
  CheckAndConvertUtils::CheckInRange<int64_t>("axis", axis, kIncludeBoth, {-rank, rank - 1}, prim_name);
  return OP_CHECK_SUCCESS;
}
}  // namespace ops
}  // namespace mindspore
