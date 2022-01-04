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

#include "ops/grad/scale_and_translate_grad.h"

#include <algorithm>
#include <set>

#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/tensor_construct_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr ScaleAndTranslateGradInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  auto grads_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto original_image_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
  auto scale_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex2]->BuildShape())[kShape];
  auto translation_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex3]->BuildShape())[kShape];
  const int64_t kShapeSize1 = 1;
  const int64_t kShapeSize2 = 4;
  const int64_t kElementsNumber = 2;
  // check grads rank'4
  (void)CheckAndConvertUtils::CheckInteger("grads's rank'", grads_shape.size(), kEqual, kShapeSize2, prim_name);
  // check original_image's rank 4
  (void)CheckAndConvertUtils::CheckInteger("original_image's rank'", original_image_shape.size(), kEqual, kShapeSize2, prim_name);
  // check scale' rank must be 1, must have 2 elements
  (void)CheckAndConvertUtils::CheckInteger("scale's rank'", scale_shape.size(), kEqual, kShapeSize1, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("scale's elements'", scale_shape[0], kEqual, kElementsNumber, prim_name);
  // check translation' rank must be 1, must have 2 elements
  (void)CheckAndConvertUtils::CheckInteger("translation's rank'", translation_shape.size(), kEqual, kShapeSize1, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("translation's elements'", translation_shape[0], kEqual, kElementsNumber, prim_name);
  //  infer output shape
  std::vector<int64_t> out_shape(4);
  out_shape.emplace_back(grads_shape[0]);
  out_shape.emplace_back(original_image_shape[1]);
  out_shape.emplace_back(original_image_shape[2]);
  out_shape.emplace_back(grads_shape[3]);
  return std::make_shared<abstract::Shape>(out_shape);
}

TypePtr ScaleAndTranslateGradInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = prim->name();
  auto grads_type = input_args[kInputIndex0]->BuildType();
  auto original_image_type = input_args[kInputIndex1]->BuildType();
  auto scale_type = input_args[kInputIndex2]->BuildType();
  auto translation_type = input_args[kInputIndex3]->BuildType();
  const std::set<TypePtr> valid_types = {kFloat32};
  std::map<std::string, TypePtr> args;
  std::map<std::string, TypePtr> scale_args;
  std::map<std::string, TypePtr> translation_args;
  // origin_image have the same type as grads
  (void)args.insert({"grads_type", grads_type});
  (void)args.insert({"original_image_type", original_image_type});
  (void)CheckAndConvertUtils::CheckTensorTypeSame(args, valid_types, prim_name);
  // check scale type
  (void)scale_args.insert({"scale_type", scale_type});
  (void)CheckAndConvertUtils::CheckTensorTypeSame(scale_args, valid_types, prim_name);
  // check translation type
  (void)translation_args.insert({"translation_type", translation_type});
  (void)CheckAndConvertUtils::CheckTensorTypeSame(translation_args, valid_types, prim_name);
  return grads_type;
}
}  // namespace

AbstractBasePtr ScaleAndTranslateGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t input_num = 4;
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, input_num, prim_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto infer_shape = ScaleAndTranslateGradInferShape(primitive, input_args);
  auto infer_type = ScaleAndTranslateGradInferType(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(ScaleAndTranslateGrad, prim::kPrimScaleAndTranslateGrad, ScaleAndTranslateGradInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
