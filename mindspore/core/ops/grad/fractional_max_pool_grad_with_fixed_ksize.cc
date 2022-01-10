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

#include "ops/grad/fractional_max_pool_grad_with_fixed_ksize.h"

#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
const int64_t index_zero = 0;
const int64_t index_one = 1;
const int64_t index_two = 2;

abstract::ShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();

  const int64_t input_dim = 4;
  auto origin_input_shape =
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[index_zero]->GetShapeTrack())[kShape];
  auto origin_input_size = origin_input_shape.size();
  CheckAndConvertUtils::CheckInteger("origin_input dim", origin_input_size, kEqual, input_dim, prim_name);

  auto out_backprop_shape =
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[index_one]->GetShapeTrack())[kShape];
  auto out_backprop_size = out_backprop_shape.size();
  CheckAndConvertUtils::CheckInteger("out_backprop dim", out_backprop_size, kEqual, input_dim, prim_name);

  auto argmax_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[index_two]->GetShapeTrack())[kShape];
  auto argmax_size = argmax_shape.size();
  CheckAndConvertUtils::CheckInteger("argmax dim", argmax_size, kEqual, input_dim, prim_name);

  for (int i = 0; i < input_dim; i++) {
    if (out_backprop_shape[i] != argmax_shape[i]) {
      MS_EXCEPTION(ValueError) << "The primitive[FractionalMaxPoolGradWithFixedKsize] argument [out_backprop] and "
                                  "argument [argmax] must have the same shape, but got out_backprop_shape["
                               << i << "] = " << out_backprop_shape[i] << " and argmax_shape[" << i
                               << "] = " << argmax_shape[i] << ".";
    }
  }

  if (origin_input_shape[0] != out_backprop_shape[0] || origin_input_shape[1] != out_backprop_shape[1]) {
    MS_EXCEPTION(ValueError) << "The first two dimension sizes of primitive[FractionalMaxPoolGradWithFixedKsize]'s "
                                "three inputs must be the equal, but got origin_input_shape[0] = "
                             << origin_input_shape[0] << ", origin_input_shape[1] = " << origin_input_shape[1]
                             << " and out_backprop_shape[0] = " << out_backprop_shape[0]
                             << ", out_backprop_shape[1] = " << out_backprop_shape[1] << ".";
  }

  return std::make_shared<abstract::Shape>(origin_input_shape);
}

TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();

  const std::set<TypePtr> origin_input_valid_types = {kInt32, kInt64};
  CheckAndConvertUtils::CheckTensorTypeValid("origin_input dtype", input_args[index_zero]->BuildType(),
                                             origin_input_valid_types, prim_name);

  const std::set<TypePtr> out_backprop_valid_types = {kFloat16, kFloat32, kFloat64, kInt32, kInt64};
  auto y_dtype = CheckAndConvertUtils::CheckTensorTypeValid("out_backprop dtype", input_args[index_one]->BuildType(),
                                                            out_backprop_valid_types, prim_name);

  const std::set<TypePtr> argmax_valid_types = {kInt64};
  CheckAndConvertUtils::CheckTensorTypeValid("argmax dtype", input_args[index_two]->BuildType(), argmax_valid_types,
                                             prim_name);

  return std::make_shared<TensorType>(y_dtype);
}
}  // namespace

AbstractBasePtr FractionalMaxPoolGradWithFixedKsizeInfer(const abstract::AnalysisEnginePtr &,
                                                         const PrimitivePtr &primitive,
                                                         const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 3;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());

  auto infer_shape = InferShape(primitive, input_args);
  auto infer_type = InferType(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(FractionalMaxPoolGradWithFixedKsize, prim::kPrimFractionalMaxPoolGradWithFixedKsize,
                             FractionalMaxPoolGradWithFixedKsizeInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
