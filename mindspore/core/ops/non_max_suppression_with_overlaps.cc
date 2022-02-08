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

#include <set>

#include "ops/non_max_suppression_with_overlaps.h"

namespace mindspore {
namespace ops {
namespace {
constexpr size_t kNonMaxSuppressionWithOverlapsInputsNum = 5;
constexpr size_t kOverlapsRank = 2;
abstract::ShapePtr NonMaxSuppressionWithOverlapsInferShape(const PrimitivePtr &primitive,
                                                           const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  (void)CheckAndConvertUtils::CheckInteger("input number", input_args.size(), kEqual,
                                           kNonMaxSuppressionWithOverlapsInputsNum, prim_name);
  for (const auto &i : input_args) {
    MS_EXCEPTION_IF_NULL(i);
  }
  CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 0);
  CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 1);

  auto overlaps_shape = std::make_shared<abstract::Shape>(
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape]);
  auto scores_shape = std::make_shared<abstract::Shape>(
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape]);
  auto max_output_size_shape = std::make_shared<abstract::Shape>(
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[2]->BuildShape())[kShape]);
  auto overlap_threshold_shape = std::make_shared<abstract::Shape>(
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[3]->BuildShape())[kShape]);
  auto score_threshold_shape = std::make_shared<abstract::Shape>(
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[4]->BuildShape())[kShape]);

  (void)CheckAndConvertUtils::CheckInteger("overlaps second dimension", overlaps_shape->shape()[0], kEqual,
                                           overlaps_shape->shape()[1], prim_name);
  (void)CheckAndConvertUtils::CheckInteger("overlaps rank", overlaps_shape->shape().size(), kEqual, kOverlapsRank,
                                           prim_name);
  (void)CheckAndConvertUtils::CheckInteger("scores rank", scores_shape->shape().size(), kEqual, 1, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("scores length", scores_shape->shape()[0], kEqual,
                                           overlaps_shape->shape()[0], prim_name);
  (void)CheckAndConvertUtils::CheckInteger("max_output_size size", max_output_size_shape->shape().size(), kEqual, 0,
                                           prim_name);
  (void)CheckAndConvertUtils::CheckInteger("overlap_threshold size", overlap_threshold_shape->shape().size(), kEqual, 0,
                                           prim_name);
  (void)CheckAndConvertUtils::CheckInteger("score_threshold size", score_threshold_shape->shape().size(), kEqual, 0,
                                           prim_name);

  auto shape_ptr = CheckAndConvertUtils::GetTensorInputShape("scores shape", input_args, 1);
  ShapeVector selected_indices_shape = {abstract::Shape::SHP_ANY};
  ShapeVector selected_indices_min_shape = {0};
  ShapeVector selected_indices_max_shape;
  if (shape_ptr->IsDynamic()) {
    selected_indices_max_shape = scores_shape->max_shape();
    return std::make_shared<abstract::Shape>(selected_indices_shape, selected_indices_min_shape,
                                             selected_indices_max_shape);
  }
  selected_indices_max_shape = scores_shape->shape();
  return std::make_shared<abstract::Shape>(selected_indices_shape, selected_indices_min_shape,
                                           selected_indices_max_shape);
}

TypePtr NonMaxSuppressionWithOverlapsInferType(const PrimitivePtr &prim,
                                               const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = prim->name();
  MS_EXCEPTION_IF_NULL(prim);
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual,
                                           kNonMaxSuppressionWithOverlapsInputsNum, prim_name);
  for (const auto &i : input_args) {
    MS_EXCEPTION_IF_NULL(i);
  }

  auto overlaps_type = input_args[0]->BuildType();
  auto scores_type = input_args[1]->BuildType();
  auto max_output_size_type = input_args[2]->BuildType();
  auto overlap_threshold_type = input_args[3]->BuildType();
  auto score_threshold_type = input_args[4]->BuildType();

  const std::set<TypePtr> valid_types = {kFloat32};
  std::map<std::string, TypePtr> args;
  args.insert({"overlaps_type", overlaps_type});
  args.insert({"scores_type", scores_type});
  (void)CheckAndConvertUtils::CheckTensorTypeSame(args, valid_types, prim_name);
  // overlap_threshold,score_threshold must be scalar
  std::map<std::string, TypePtr> args2;
  args2.insert({"overlap_threshold_type", overlap_threshold_type});
  args2.insert({"score_threshold_type", score_threshold_type});
  (void)CheckAndConvertUtils::CheckScalarOrTensorTypesSame(args2, valid_types, prim_name);
  // max_output_size must be scalar
  const std::set<TypePtr> valid_types2 = {kInt32};
  std::map<std::string, TypePtr> args3;
  args3.insert({"max_output_size_type", max_output_size_type});
  (void)CheckAndConvertUtils::CheckScalarOrTensorTypesSame(args3, valid_types2, prim_name);
  return max_output_size_type;
}
}  // namespace

AbstractBasePtr NonMaxSuppressionWithOverlapsInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                                   const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 5;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto infer_type = NonMaxSuppressionWithOverlapsInferType(primitive, input_args);
  auto infer_shape = NonMaxSuppressionWithOverlapsInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(NonMaxSuppressionWithOverlaps, prim::kPrimNonMaxSuppressionWithOverlaps,
                             NonMaxSuppressionWithOverlapsInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
