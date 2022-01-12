/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
abstract::ShapePtr RandomPoissonV2InferShape(const PrimitivePtr &primitive,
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
  auto in_shape_x = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto in_shape_y = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  std::vector<int64_t> output_shape;
  output_shape.push_back(x_shape[0]);
  output_shape.push_back(num_samples_shape[0]);
  return std::make_shared<abstract::Shape>(output_shape);
}
}  // namespace

AbstractBasePtr RandomPoissonV2Infer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputsNum = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kInputsNum, primitive->name());
  auto infertype = RandomPoissonV2InferType(primitive, input_args);
  auto infershape = RandomPoissonV2InferShape(primitive, input_args);
  return abstract::MakeAbstract(infershape, infertype);
}

REGISTER_PRIMITIVE_EVAL_IMPL(RandomPoissonV2, prim::kPrimRandomPoissonV2, RandomPoissonV2Infer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
