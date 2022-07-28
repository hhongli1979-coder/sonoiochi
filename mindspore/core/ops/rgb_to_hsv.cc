/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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
#include "ops/rgb_to_hsv.h"
#include <set>
#include <memory>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr RGBToHSVInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto input_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  const int64_t kNumDims = 4;
  const int64_t kLastDim = 3;
  const int64_t input_dims = SizeToLong(input_shape.size());
  const int64_t input_last_dims = SizeToLong(input_shape.cend()[-1]);
  CheckAndConvertUtils::CheckInteger("the dimension of [images]", input_dims, kEqual, kNumDims, kNameRGBToHSV);
  CheckAndConvertUtils::CheckInteger("the last dimension of the shape of [images]", input_last_dims, kEqual, kLastDim,
                                     kNameRGBToHSV);

  return std::make_shared<abstract::Shape>(input_shape);
}

TypePtr RGBToHSVInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto input_dtype = input_args[0]->BuildType();
  const std::set<TypePtr> input_valid_types = {kFloat16, kFloat32, kFloat64};
  CheckAndConvertUtils::CheckTensorTypeValid("images", input_dtype, input_valid_types, kNameRGBToHSV);
  return input_dtype;
}
}  // namespace

MIND_API_OPERATOR_IMPL(RGBToHSV, BaseOperator);
AbstractBasePtr RGBToHSVInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                              const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  constexpr int64_t input_num = 1;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto types = RGBToHSVInferType(primitive, input_args);
  auto shapes = RGBToHSVInferShape(primitive, input_args);
  return abstract::MakeAbstract(shapes, types);
}

REGISTER_PRIMITIVE_EVAL_IMPL(RGBToHSV, prim::kPrimRGBToHSV, RGBToHSVInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
