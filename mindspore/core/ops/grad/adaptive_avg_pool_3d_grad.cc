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

#include "ops/grad/adaptive_avg_pool_3d_grad.h"
#include <set>
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
abstract::ShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto input_grad_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto orig_input_shape_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];

  const int64_t input_grad_dims = SizeToLong(input_grad_shape.size());
  const int64_t orig_input_shape_dims = SizeToLong(orig_input_shape_shape.size());
  CheckAndConvertUtils::CheckInRange("input_grad_dim", input_grad_dims, kIncludeBoth, {4, 5},
                                     kNameAdaptiveAvgPool3dGrad);
  CheckAndConvertUtils::CheckInteger("orig_input_shape_dims", orig_input_shape_dims, kEqual, 1,
                                     kNameAdaptiveAvgPool3dGrad);
  CheckAndConvertUtils::CheckInRange("orig_input_shape_elem", orig_input_shape_shape[0], kIncludeBoth, {4, 5},
                                     kNameAdaptiveAvgPool3dGrad);
  std::vector<int64_t> orig_input_shape_value_vec(input_grad_dims);
  auto orig_input_shape = input_args[1];
  MS_EXCEPTION_IF_NULL(orig_input_shape);
  if (orig_input_shape->isa<abstract::AbstractTensor>()) {
    auto orig_input_shape_value = orig_input_shape->BuildValue();
    MS_EXCEPTION_IF_NULL(orig_input_shape_value);
    if (!orig_input_shape_value->isa<None>() && !orig_input_shape_value->isa<AnyValue>()) {
      auto orig_input_shape_tensor = orig_input_shape_value->cast<tensor::TensorPtr>();
      auto value = reinterpret_cast<int32_t *>(orig_input_shape_tensor->data_c());
      MS_EXCEPTION_IF_NULL(value);
      for (int64_t i = 0; i < input_grad_dims; ++i) {
        orig_input_shape_value_vec[i] = value[i] > 0 ? value[i] : 1;
      }
    }
  }
  return std::make_shared<abstract::Shape>(orig_input_shape_value_vec);
}

TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto input_grad_dtype = input_args[0]->BuildType();
  auto orig_input_shape_dtype = input_args[1]->BuildType();
  const std::set<TypePtr> input_grad_valid = {kInt8, kInt16, kInt32, kInt64, kUInt8, kFloat16, kFloat32, kFloat64};
  const std::set<TypePtr> orig_inputs_valid = {kInt32};
  CheckAndConvertUtils::CheckTensorTypeValid("input_grad_dtype", input_grad_dtype, input_grad_valid,
                                             kNameAdaptiveAvgPool3dGrad);
  CheckAndConvertUtils::CheckTensorTypeValid("orig_input_shape_dtype", orig_input_shape_dtype, orig_inputs_valid,
                                             kNameAdaptiveAvgPool3dGrad);
  return input_grad_dtype;
}

AbstractBasePtr AdaptiveAvgPool3dGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  constexpr int64_t input_num = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto types = InferType(primitive, input_args);
  auto shapes = InferShape(primitive, input_args);
  return abstract::MakeAbstract(shapes, types);
}

REGISTER_PRIMITIVE_EVAL_IMPL(AdaptiveAvgPool3dGrad, prim::kPrimAdaptiveAvgPool3dGrad, AdaptiveAvgPool3dGradInfer,
                             nullptr, true);
}  // namespace ops
}  // namespace mindspore
