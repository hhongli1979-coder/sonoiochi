/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "ops/select.h"
#include <memory>
#include <set>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/tensor_construct_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
// select
namespace {
abstract::ShapePtr SelectInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  // check
  auto cond_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  auto y_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[2]->BuildShape())[kShape];
  if (cond_shape != x_shape || cond_shape != y_shape) {
    MS_EXCEPTION(ValueError) << "For " << prim_name << " The x_shape and y_shape must be the same as cond_shape."
                             << "cond_shape: " << cond_shape << ", x_shape: " << x_shape << ", y_shape: " << y_shape;
  }
  return std::make_shared<abstract::Shape>(cond_shape);
}

TypePtr SelectInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  // check
  auto cond_type = input_args[0]->BuildType();
  auto x_type = input_args[1]->BuildType();
  auto y_type = input_args[2]->BuildType();
  if (!x_type->isa<TensorType>()) {
    MS_EXCEPTION(TypeError) << "The type of x must be Tensor, but got: " << x_type->ToString();
  }
  if (!y_type->isa<TensorType>()) {
    MS_EXCEPTION(TypeError) << "The type of y must be Tensor, but got: " << y_type->ToString();
  }
  CheckAndConvertUtils::CheckTensorTypeValid("cond_shape", cond_type, {kBool}, prim_name);
  std::map<std::string, TypePtr> types;
  types.emplace("x", x_type);
  types.emplace("y", y_type);
  CheckAndConvertUtils::CheckTensorTypeSame(types, common_valid_types, prim->name());
  auto tensor_type = x_type->cast<TensorTypePtr>();
  return tensor_type->element();
}
}  // namespace
AbstractBasePtr SelectInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                            const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto abs = std::make_shared<abstract::AbstractTensor>(SelectInferType(primitive, input_args),
                                                        SelectInferShape(primitive, input_args));
  return abs;
}
REGISTER_PRIMITIVE_EVAL_IMPL(Select, prim::kPrimSelect, SelectInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
