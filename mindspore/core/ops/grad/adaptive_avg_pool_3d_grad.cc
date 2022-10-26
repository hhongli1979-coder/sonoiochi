/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "ops/grad/adaptive_avg_pool_3d_grad.h"

#include <set>

#include "abstract/param_validator.h"
#include "mindapi/src/helper.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
constexpr int64_t kMaxShapeAdaptiveAvgPool3DGrap = 100;
abstract::ShapePtr InferShapeAdaptiveAvgPool3DGrad(const PrimitivePtr &primitive,
                                                   const std::vector<AbstractBasePtr> &input_args) {
  auto input_grad_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  if (IsDynamicRank(input_grad_shape)) {
    return std::make_shared<abstract::Shape>(std::vector<int64_t>{-1, -1, -1, -1, -1});
  }
  auto orig_input_shape = GetShapeValue(primitive, input_args[1]);
  if (!IsDynamicRank(orig_input_shape)) {
    const int64_t input_grad_dims = SizeToLong(input_grad_shape.size());
    const int64_t orig_input_shape_dims = SizeToLong(orig_input_shape.size());
    CheckAndConvertUtils::CheckInRange("input_grad_dim", input_grad_dims, kIncludeBoth, {4, 5},
                                       kNameAdaptiveAvgPool3DGrad);
    CheckAndConvertUtils::CheckInRange("orig_input_shape_dims", orig_input_shape_dims, kIncludeBoth, {4, 5},
                                       kNameAdaptiveAvgPool3DGrad);
  }
  auto ret_shape = std::make_shared<abstract::Shape>(orig_input_shape);
  return ret_shape;
}

TypePtr InferTypeAdaptiveAvgPool3DGrad(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto input_grad_dtype = input_args[0]->BuildType();
  auto orig_input_shape_dtype = input_args[1]->BuildType();
  const std::set<TypePtr> input_grad_valid = {kInt8, kInt16, kInt32, kInt64, kUInt8, kFloat16, kFloat32, kFloat64};
  const std::set<TypePtr> orig_inputs_valid = {kInt32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("input_grad", input_grad_dtype, input_grad_valid,
                                                   kNameAdaptiveAvgPool3DGrad);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("orig_input_shape", orig_input_shape_dtype, orig_inputs_valid,
                                                   kNameAdaptiveAvgPool3DGrad);
  return input_grad_dtype;
}
}  // namespace

MIND_API_OPERATOR_IMPL(AdaptiveAvgPool3DGrad, BaseOperator);
AbstractBasePtr AdaptiveAvgPool3DGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  constexpr int64_t input_num = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto types = InferTypeAdaptiveAvgPool3DGrad(primitive, input_args);
  auto shapes = InferShapeAdaptiveAvgPool3DGrad(primitive, input_args);
  return abstract::MakeAbstract(shapes, types);
}

REGISTER_PRIMITIVE_EVAL_IMPL(AdaptiveAvgPool3DGrad, prim::kPrimAdaptiveAvgPool3DGrad, AdaptiveAvgPool3DGradInfer,
                             nullptr, true);
}  // namespace ops
}  // namespace mindspore
