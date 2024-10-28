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

#include "infer/ops_func_impl/muls.h"
#include <map>
#include <memory>
#include <string>
#include <utility>
#include "ops/ops_func_impl/simple_infer.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "ir/dtype.h"
#include "op_def/op_name.h"
#include "utils/check_convert_utils.h"

namespace mindspore::ops {

static inline bool IsIntegralType(TypeId t) {
  return t == kNumberTypeInt8 || t == kNumberTypeInt16 || t == kNumberTypeInt32 || t == kNumberTypeInt64 ||
         t == kNumberTypeUInt8 || t == kNumberTypeUInt16 || t == kNumberTypeUInt32 || t == kNumberTypeUInt64;
}

static inline bool IsFloatType(TypeId t) {
  return t == kNumberTypeFloat16 || t == kNumberTypeFloat32 || t == kNumberTypeFloat64 || t == kNumberTypeBFloat16;
}

BaseShapePtr MulsFuncImpl::InferShape(const PrimitivePtr &primitive,
                                               const std::vector<AbstractBasePtr> &input_args) const {
  MS_LOG(WARNING) << "BaseShapePtr MulsFuncImpl::InferShape" << "\n";

  auto input_shape = input_args[kIndex0]->GetShape();
  return input_shape->Clone();
}

TypePtr MulsFuncImpl::InferType(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) const {
  MS_LOG(WARNING) << "TypePtr MulsFuncImpl::InferType" << "\n";

  auto input_type_x = input_args[kInputIndex0]->GetType();
  auto input_type_alpha = input_args[kInputIndex1]->GetType();
  MS_LOG(WARNING) << "input_type_x: " << input_type_x << "\n";
  MS_LOG(WARNING) << "input_type_alpha: " << input_type_alpha << "\n";

  std::map<std::string, TypePtr> types;

  (void)types.emplace("x", input_args[kInputIndex0]->GetType());
  (void)types.emplace("y", input_args[kInputIndex1]->GetType());

  return CheckAndConvertUtils::CheckMathBinaryOpTensorType(types, common_valid_types_with_complex_and_bool, primitive->name());
}

TypePtrList MulsFuncImpl::InferType(const PrimitivePtr &primitive, const ValuePtrList &input_values) const {
  MS_LOG(WARNING) << "TypePtrList MulsFuncImpl::InferType" << "\n";

  const auto &input_tensor = input_values[kIndex0]->cast<tensor::BaseTensorPtr>();
  MS_EXCEPTION_IF_NULL(input_tensor);
  const auto &other_scalar = input_values[kIndex1]->cast<ScalarPtr>();
  MS_EXCEPTION_IF_NULL(other_scalar);
  const auto &input_type = input_tensor->Dtype();
  const auto &input_type_id = input_tensor->Dtype()->type_id();
  const auto &other_type = other_scalar->type();
  const auto &other_type_id = other_scalar->type()->type_id();

  MS_LOG(WARNING) << "input_type: " << input_type << "\n";
  MS_LOG(WARNING) << "input_type_id: " << input_type_id << "\n";
  MS_LOG(WARNING) << "other_type: " << other_type << "\n";
  MS_LOG(WARNING) << "other_type_id: " << other_type_id << "\n";

  bool isFloatScalar = IsFloatType(other_type_id);
  bool isIntTensor = IsIntegralType(input_type_id);

  if (isFloatScalar && isIntTensor) {
    return {other_type};
  } else if (input_type_id == kNumberTypeBool) {
    return {other_type};
  } else {
    return {input_type};
  }
}

ShapeArray MulsFuncImpl::InferShape(const PrimitivePtr &primitive, const ValuePtrList &input_values) const {
  MS_LOG(WARNING) << "ShapeArray MulsFuncImpl::InferShape" << "\n";

  const auto &input_tensor = input_values[kIndex0]->cast<tensor::BaseTensorPtr>();
  MS_EXCEPTION_IF_NULL(input_tensor);
  return {input_tensor->shape()};
}
REGISTER_SIMPLE_INFER(kNameMuls, MulsFuncImpl)
}  // namespace mindspore::ops
