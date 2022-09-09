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
#include "ops/polar.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
TypePtr PolarInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto abs_dtype = input_args[0]->BuildType();
  auto angle_dtype = input_args[1]->BuildType();
  const std::set<TypePtr> valid_types = {kFloat32, kFloat64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("abs", abs_dtype, valid_types, prim->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("angle", angle_dtype, valid_types, prim->name());
  std::cout << "xxxxx" << std::endl;

  std::map<std::string, TypePtr> types;
  (void)types.emplace("abs", abs_dtype);
  (void)types.emplace("angle", angle_dtype);
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types,valid_types,prim->name());

  auto input_tensor = abs_dtype->cast<TensorTypePtr>();
  TypeId input_tensor_id = input_tensor->element()->type_id(); 
  return input_tensor_id == kNumberTypeFloat32 ? std::make_shared<TensorType>(kComplex64)
                                               : std::make_shared<TensorType>(kComplex128);
}

abstract::ShapePtr PolarInferShape(const PrimitivePtr &primitive,
                                             const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto abs_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto angle_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
  if(abs_shape.size() != angle_shape.size()){
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << "', the shape of two inputs must have the same size, but got 'abs' shape size:"
                             << abs_shape.size() << ", 'angle' shape size:" << angle_shape.size()<<".";
  }

  return std::make_shared<abstract::Shape>(abs_shape);
}


}  // namespace
MIND_API_OPERATOR_IMPL(Polar, BaseOperator);
AbstractBasePtr PolarInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                     const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto infer_type = PolarInferType(primitive, input_args);
  auto infer_shape = PolarInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(Polar, prim::kPrimPolar, PolarInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
