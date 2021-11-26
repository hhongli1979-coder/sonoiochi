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
  const int64_t input_num = 2;
  (void)CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kEqual, input_num,
                                           prim_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto num_samples_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  if (x_shape.size() != 2) {
    MS_EXCEPTION(ValueError) << "The rank of input need to be equal to 2, but got " << x_shape.size();
  }
  if (num_samples_shape.size() != 0) {
    MS_EXCEPTION(ValueError) << "The rank of num_samples need to be equal to 0, but got " << num_samples_shape.size();
  }
  //  if (x_shape[1] != 2) {
  //    MS_EXCEPTION(ValueError) << "The last dimension of input must be 2, but got " << std::to_string(x_shape[1]);
  //  }
  std::vector<int64_t> output_shape;
  output_shape.push_back(x_shape[0]);
  output_shape.push_back(num_samples_shape[0]);
  return std::make_shared<abstract::Shape>(output_shape);
}

TypePtr MultinomialInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  const int64_t input_num = 2;
  (void)CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kEqual, input_num,
                                           prim_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  std::map<std::string, TypePtr> types;
  std::set<TypePtr> valid_types = {kFloat16, kFloat32, kFloat64};
  auto x_type = input_args[0]->BuildType();
  auto num_samples_type = input_args[1]->BuildType();
  const std::set valid_types_1 = {kFloat16, kFloat32, kFloat64};
  const std::set valid_types_2 = {kInt32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("input_x", x_type, valid_types_1, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("num_samples", num_samples_type, valid_types_2, prim_name);
  return x_type;
}
}  // namespace

AbstractBasePtr MultinomialInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                 const std::vector<AbstractBasePtr> &input_args) {
  auto infertype = MultinomialInferType(primitive, input_args);
  auto infershape = MultinomialInferShape(primitive, input_args);
  return abstract::MakeAbstract(infershape, infertype);
}

REGISTER_PRIMITIVE_EVAL_IMPL(Multinomial, prim::kPrimMultinomial, MultinomialInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
