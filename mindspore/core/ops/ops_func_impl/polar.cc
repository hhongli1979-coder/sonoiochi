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
#include <map>
#include <vector>
#include <string>
#include <memory>
#include <set>
#include "ops/ops_func_impl/polar.h"
#include "ops/op_name.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr PolarFuncImpl::InferShape(const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  // Get abs tensor shape
  auto abs_shape_ptr = input_args[kInputIndex0]->GetShape();
  MS_EXCEPTION_IF_NULL(abs_shape_ptr);
  const auto &abs_shape = abs_shape_ptr->GetShapeVector();
  // Get angle shape
  auto angle_shape_ptr = input_args[kInputIndex1]->GetShape();
  MS_EXCEPTION_IF_NULL(angle_shape_ptr);
  const auto &angle_shape = angle_shape_ptr->GetShapeVector();

  if (IsDynamicRank(abs_shape) && IsDynamicRank(angle_shape)) {
    return std::make_shared<abstract::Shape>(abs_shape);
  }

  if (abs_shape != angle_shape && !IsDynamic(abs_shape) && !IsDynamic(angle_shape)) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name
                             << ", shape of inputs should be the same, but get shape of input[0] : " << abs_shape
                             << " , shape of input[1] : " << angle_shape << " .";
  }
  auto output_shape = abs_shape;
  for (size_t idx = 0; idx < output_shape.size(); ++idx) {
    output_shape[idx] = (output_shape[idx] == -1) ? angle_shape[idx] : output_shape[idx];
  }
  return std::make_shared<abstract::Shape>(output_shape);
}

TypePtr PolarFuncImpl::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  std::map<std::string, TypePtr> types;
  auto prim_name = primitive->name();
  auto abs_input_type = input_args[0]->GetType();
  auto angle_input_type = input_args[1]->GetType();
  (void)types.emplace("abs", abs_input_type);
  (void)types.emplace("angle", angle_input_type);
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, std::set<TypePtr>{kFloat32, kFloat64}, prim_name);
  auto abs_input_tensor = abs_input_type->cast<TensorTypePtr>();
  TypeId abs_input_tensor_id = abs_input_tensor->element()->type_id();
  return abs_input_tensor_id == kNumberTypeFloat32 ? std::make_shared<TensorType>(kComplex64)
                                                   : std::make_shared<TensorType>(kComplex128);
}
}  // namespace ops
}  // namespace mindspore
