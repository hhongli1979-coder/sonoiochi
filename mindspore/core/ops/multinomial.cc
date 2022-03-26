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
#include "ops/multinomial.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include <iostream>
#include <map>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"
#include "abstract/param_validator.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr MultinomialInferShape(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  std::cout << "======get x_shape successfully======= "<< std::endl;
  if (x_shape.size() != 2 && x_shape.size() != 1) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << "', Input[0] should be a matrix or a 1-D tensor, but got rank " << x_shape.size() << ".";
  }
  auto num_samples_val = 0;
  if (input_args[1]->isa<abstract::AbstractTensor>()) {
    const std::set<TypePtr> valid_types = {kInt32};
    CheckAndConvertUtils::CheckTensorTypeValid("num_samples", input_args[1]->BuildType(), valid_types, primitive->name());
    auto num_samples = input_args[1]->cast<abstract::AbstractTensorPtr>();
    auto num_samples_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->GetShapeTrack())[kShape];
    CheckAndConvertUtils::CheckInteger("num_samples shape", num_samples_shape.size(), kEqual, 0, primitive->name());
    MS_EXCEPTION_IF_NULL(num_samples);
    auto num_samples_value_ptr = num_samples->BuildValue();
    if (num_samples_value_ptr->isa<tensor::Tensor>()) {
      MS_EXCEPTION_IF_NULL(num_samples_value_ptr);
      auto num_samples_tensor = num_samples_value_ptr->cast<tensor::TensorPtr>();
      MS_EXCEPTION_IF_NULL(num_samples_tensor);
      num_samples_val = *static_cast<int64_t *>(num_samples_tensor->data_c());
    }
  } else if (input_args[1]->isa<abstract::AbstractScalar>()) {
    auto num_samples = input_args[1]->cast<abstract::AbstractScalarPtr>();
    auto num_samples_value_ptr = num_samples->BuildValue();
    if (!num_samples_value_ptr->isa<Int64Imm>()) {
      MS_EXCEPTION(TypeError) << "For primitive[" << prim_name << "], the num_samples"
                              << " must be a Int, but got " << num_samples_value_ptr->ToString();
    }
    num_samples_val = GetValue<int64_t>(num_samples->BuildValue());
  } else {
    MS_EXCEPTION(TypeError) << "For primitive[" << prim_name << "], the num_samples must be"
                            << "int or a scalar Tensor, but got" << input_args[1]->type_name();
  }



  std::vector<int64_t> output_shape;
  if (x_shape.size() == 2) {
    output_shape.push_back(x_shape[0]);
  }
  output_shape.push_back(num_samples_val);
  std::cout << output_shape << std::endl;
  std::cout << "======x_shape======= " << x_shape << std::endl;
  std::cout << "======outshape======= " << output_shape << std::endl;
  return std::make_shared<abstract::Shape>(output_shape);

}

TypePtr MultinomialInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto x_type = input_args[0]->BuildType();
  std::cout << "=========get x_type successful"<< std::endl;
  std::cout << "=========x_type's value is "<< x_type << std::endl;
  auto num_samples_type = input_args[1]->BuildType();
  std::cout << "=========get num_samples_type successful"<< std::endl;
  std::cout << "=========num_samples_type's value is "<< num_samples_type << std::endl;
  const std::set valid_types_1 = {kFloat16, kFloat32, kFloat64};
  const std::set valid_types_2 = {kInt64, kInt32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("input_x", x_type, valid_types_1, prim_name);
  std::cout << "=========check x_type successful"<< std::endl;
  (void)CheckAndConvertUtils::CheckTypeValid("num_samples", num_samples_type, valid_types_2, prim_name);
  std::cout << "=========check num_samples_type successful"<< std::endl;
  auto dtype = GetValue<TypePtr>(prim->GetAttr("dtype"));
  std::cout << "=========get dtype successful"<< std::endl;
  std::cout << "=========dtype's value is "<< dtype << std::endl;
  const std::set valid_types_3 = {kInt32, kInt64};
  auto out_type = CheckAndConvertUtils::CheckTypeValid("dtype", dtype->cast<TypePtr>(), valid_types_3, prim->name());
  std::cout << "=========out_type's value is "<< out_type << std::endl;
  return out_type;
}
}  // namespace

AbstractBasePtr MultinomialInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                 const std::vector<AbstractBasePtr> &input_args) {
  const int64_t input_num = 2;
  (void)CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kEqual, input_num,
                                           primitive->name());
  std::cout << "======finish check input numbers======= "<< std::endl;
  auto infertype = MultinomialInferType(primitive, input_args);
  std::cout << "=========exectue infertype successfully=========" << std::endl;
  auto infershape = MultinomialInferShape(primitive, input_args);
  std::cout << "=========exectue InferShape successfully========" << std::endl;
  return abstract::MakeAbstract(infershape, infertype);
}

MIND_API_BASE_IMPL(Multinomial, PrimitiveC, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(Multinomial, prim::kPrimMultinomial, MultinomialInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
