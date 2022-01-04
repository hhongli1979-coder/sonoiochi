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

#include "ops/scale_and_translate.h"

#include <algorithm>
#include <set>

#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/tensor_construct_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr ScaleAndTranslateInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  auto images_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto size_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
  auto scale_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex2]->BuildShape())[kShape];
  auto translation_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex3]->BuildShape())[kShape];
  auto size_value = CheckAndConvertUtils::CheckTensorIntValue("size_value", input_args[kInputIndex1]->BuildValue(), prim_name);
  const int64_t kShapeSize = 1;
  const int64_t kElementsNumber = 2;
  const int64_t kImagesShapeSize = 4;
  // check images' rank must be 4
  (void)CheckAndConvertUtils::CheckInteger("images's rank'", images_shape.size(), kEqual, kImagesShapeSize, prim_name);
  // check size' rank must be 1, must have 2 elements
  (void)CheckAndConvertUtils::CheckInteger("size's rank'", size_shape.size(), kEqual, kShapeSize, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("size's elements'", size_shape[0], kEqual, kElementsNumber, prim_name);
  // check scale' rank must be 1, must have 2 elements
  (void)CheckAndConvertUtils::CheckInteger("scale's rank'", scale_shape.size(), kEqual, kShapeSize, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("scale's elements'", scale_shape[0], kEqual, kElementsNumber, prim_name);
  // check translation' rank must be 1, must have 2 elements
  (void)CheckAndConvertUtils::CheckInteger("translation's rank'", translation_shape.size(), kEqual, kShapeSize, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("translation's elements'", translation_shape[0], kEqual, kElementsNumber, prim_name);
  //  infer resized_images's shape
  std::vector<int64_t> out_shape(4);
  out_shape.emplace_back(images_shape[0]);
  out_shape.emplace_back(size_value[0]);
  out_shape.emplace_back(size_value[1]);
  out_shape.emplace_back(images_shape[3]);
  return std::make_shared<abstract::Shape>(out_shape);
}

TypePtr ScaleAndTranslateInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = prim->name();
  auto images_type = input_args[kInputIndex0]->BuildType();
  auto size_type = input_args[kInputIndex1]->BuildType();
  auto scale_type = input_args[kInputIndex2]->BuildType();
  auto translation_type = input_args[kInputIndex3]->BuildType();
  const std::set<TypePtr> images_valid_types = {kInt8, kUInt8, kInt16, kUInt16, kInt32, kInt64, kFloat16, kFloat32, kFloat64};
  const std::set<TypePtr> size_valid_types = {kInt32};
  const std::set<TypePtr> valid_types = {kFloat32};
  std::map<std::string, TypePtr> images_args;
  std::map<std::string, TypePtr> size_args;
  std::map<std::string, TypePtr> scale_args;
  std::map<std::string, TypePtr> translation_args;
  (void)images_args.insert({"images_type", images_type});
  (void)CheckAndConvertUtils::CheckTensorTypeSame(images_args, images_valid_types, prim_name);
  (void)size_args.insert({"size_type", size_type});
  (void)CheckAndConvertUtils::CheckTensorTypeSame(size_args, size_valid_types, prim_name);
  (void)scale_args.insert({"scale_type", scale_type});
  (void)CheckAndConvertUtils::CheckTensorTypeSame(scale_args, valid_types, prim_name);
  (void)translation_args.insert({"translation_type", translation_type});
  (void)CheckAndConvertUtils::CheckTensorTypeSame(translation_args, valid_types, prim_name);
  return kFloat32;
}
}  // namespace

AbstractBasePtr ScaleAndTranslateInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t input_num = 4;
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, input_num, prim_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto infer_shape = ScaleAndTranslateInferShape(primitive, input_args);
  auto infer_type = ScaleAndTranslateInferType(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(ScaleAndTranslate, prim::kPrimScaleAndTranslate, ScaleAndTranslateInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore