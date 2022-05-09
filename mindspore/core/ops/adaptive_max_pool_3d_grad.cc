/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include "ops/adaptive_max_pool_3d_grad.h"
#include <set>
#include <memory>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
constexpr auto kNameAdaptiveMaxPool3dGrad = "AdaptiveMaxPool3dGrad";

abstract::ShapePtr AdaptiveMaxPool3dGradInferShape(const PrimitivePtr &primitive,
  const std::vector<AbstractBasePtr> &input_args) {
  auto input_grad_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  auto argmax_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[2]->BuildShape())[kShape];

  const int64_t input_grad_dims = SizeToLong(input_grad_shape.size());
  const int64_t x_dims = SizeToLong(x_shape.size());
  const int64_t argmax_dim = SizeToLong(argmax_shape.size());
  CheckAndConvertUtils::CheckInRange("input_grad_dim", input_grad_dims, kIncludeBoth, {4, 5},
                                     kNameAdaptiveMaxPool3dGrad);
  CheckAndConvertUtils::CheckInRange("x_dim", x_dims, kIncludeBoth, {4, 5}, kNameAdaptiveMaxPool3dGrad);
  CheckAndConvertUtils::CheckInRange("argmax_dim", argmax_dim, kIncludeBoth, {4, 5}, kNameAdaptiveMaxPool3dGrad);
  CheckAndConvertUtils::CheckInteger("input_grad_dims", input_grad_dims, kEqual, x_dims, kNameAdaptiveMaxPool3dGrad);
  CheckAndConvertUtils::CheckInteger("argmax_dim", argmax_dim, kEqual, x_dims, kNameAdaptiveMaxPool3dGrad);
  if (input_grad_shape != argmax_shape) {
    MS_LOG(EXCEPTION) << "Input grad shape must be same with argmax shape.";
  }
  return std::make_shared<abstract::Shape>(x_shape);
}

TypePtr AdaptiveMaxPool3dGradInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto input_grad_dtype = input_args[0]->BuildType();
  auto x_dtype = input_args[1]->BuildType();
  auto argmax_dtype = input_args[2]->BuildType();
  const std::set<TypePtr> real_number_types = {kInt8,   kInt16,  kInt32,   kInt64,   kUInt8,  kUInt16,
                                               kUInt32, kUInt64, kFloat16, kFloat32, kFloat64};
  const std::set<TypePtr> argmax_valid_types = {kInt32};
  CheckAndConvertUtils::CheckTensorTypeValid("input_grad_dtype", input_grad_dtype, real_number_types,
                                             kNameAdaptiveMaxPool3dGrad);
  CheckAndConvertUtils::CheckTensorTypeValid("x_dtype", x_dtype, real_number_types, kNameAdaptiveMaxPool3dGrad);
  CheckAndConvertUtils::CheckTensorTypeValid("argmax_dtype", argmax_dtype, argmax_valid_types,
                                             kNameAdaptiveMaxPool3dGrad);
  return x_dtype;
}
}  // namespace

MIND_API_BASE_IMPL(AdaptiveMaxPool3dGrad, PrimitiveC, BaseOperator);
AbstractBasePtr AdaptiveMaxPool3dGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  constexpr int64_t input_num = 3;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto types = AdaptiveMaxPool3dGradInferType(primitive, input_args);
  auto shapes = AdaptiveMaxPool3dGradInferShape(primitive, input_args);
  return abstract::MakeAbstract(shapes, types);
}
REGISTER_PRIMITIVE_EVAL_IMPL(AdaptiveMaxPool3dGrad, prim::kPrimAdaptiveMaxPool3dGrad, AdaptiveMaxPool3dGradInfer,
                             nullptr, true);
}  // namespace ops
}  // namespace mindspore
