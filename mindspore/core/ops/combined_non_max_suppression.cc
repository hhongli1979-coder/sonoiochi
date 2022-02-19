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

#include "ops/combined_non_max_suppression.h"

#include <algorithm>
#include <set>
#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "utils/tensor_construct_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::TupleShapePtr CombinedNonMaxSuppressionInferShape(const PrimitivePtr &primitive,
                                              const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  auto input0_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto input1_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
  auto input2_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex2]->BuildShape())[kShape];
  auto input3_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex3]->BuildShape())[kShape];
  auto input4_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex4]->BuildShape())[kShape];
  auto input5_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex5]->BuildShape())[kShape];
  const int64_t kInputDimension0 = 4;
  const int64_t kInputDimension1 = 3;
  const int64_t k4 = 4;
  (void)CheckAndConvertUtils::CheckInteger("input0 dim", input0_shape.size(), kEqual, kInputDimension0, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("input1 dim", input1_shape.size(), kEqual, kInputDimension1, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("input2 dim", input2_shape.size(), kEqual, 0, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("input3 dim", input3_shape.size(), kEqual, 0, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("input4 dim", input4_shape.size(), kEqual, 0, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("input5 dim", input5_shape.size(), kEqual, 0, prim_name);
  if (input0_shape[0] != input1_shape[0]) {
    MS_EXCEPTION(ValueError) << "For " << primitive->name()
                             << " The input0's 1st dim is not same with the input1's 1st dim";
  }
  if (input0_shape[1] != input1_shape[1]) {
    MS_EXCEPTION(ValueError) << "For " << primitive->name()
                             << " The input0's 2nd dim is not same with the input1's 2nd dim";
  }
  if (input0_shape[kInputIndex2] != input1_shape[kInputIndex2] && input0_shape[kInputIndex2] != 1) {
    MS_EXCEPTION(ValueError) << "For " << primitive->name()
                             << " The input0's 3rd dim is not same with the input1's 3rd dim or 1";
  }
  if (input0_shape[kInputIndex3] != k4) {
    MS_EXCEPTION(ValueError) << "For " << primitive->name() << " The input0's 4th dim is not equal to 4";
  }
  int64_t bs = input0_shape[0];
  int64_t num_boxes = input0_shape[1];
  ShapeVector nmsed_boxes_shape = {bs, -1, 4};
  ShapeVector max_nmsed_boxes_shape = {bs, num_boxes, 4};
  ShapeVector min_nmsed_boxes_shape = {1, 1, 4};
  auto shape1 = std::make_shared<abstract::Shape>(nmsed_boxes_shape, min_nmsed_boxes_shape, max_nmsed_boxes_shape);
  ShapeVector nmsed_scores_shape = {bs, -1};
  ShapeVector max_nmsed_scores_shape = {bs, num_boxes};
  ShapeVector min_nmsed_scores_shape = {1, 1};
  auto shape2 = std::make_shared<abstract::Shape>(nmsed_scores_shape, min_nmsed_scores_shape, max_nmsed_scores_shape);
  ShapeVector nmsed_class_shape = {bs, -1};
  ShapeVector max_nmsed_class_shape = {bs, num_boxes};
  ShapeVector min_nmsed_class_shape = {1, 1};
  auto shape3 = std::make_shared<abstract::Shape>(nmsed_class_shape, min_nmsed_class_shape, max_nmsed_class_shape);
  ShapeVector valid_detection = {bs};
  auto shape4 = std::make_shared<abstract::Shape>(valid_detection);
  return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{shape1, shape2, shape3, shape4});
}

TuplePtr CombinedNonMaxSuppressionInferType(const PrimitivePtr &primitive,
                                            const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  auto input0_type = input_args[kInputIndex0]->BuildType();
  auto input1_type = input_args[kInputIndex1]->BuildType();
  auto input2_type = input_args[kInputIndex2]->BuildType();
  auto input3_type = input_args[kInputIndex3]->BuildType();
  auto input4_type = input_args[kInputIndex4]->BuildType();
  auto input5_type = input_args[kInputIndex5]->BuildType();
  const std::set valid_type_float32 = {kFloat32};
  const std::set valid_type_int = {kInt32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("boxes", input0_type, valid_type_float32, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("scores", input1_type, valid_type_float32, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("max_output_size_per_class", input2_type, valid_type_int, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("max_total_size", input3_type, valid_type_int, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("iou_threshold", input4_type, valid_type_float32, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("score_threshold", input5_type, valid_type_float32, prim_name);
  return std::make_shared<Tuple>(std::vector<TypePtr>{kFloat32, kFloat32, kFloat32, kInt32});
}
}  // namespace

AbstractBasePtr CombinedNonMaxSuppressionInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                 const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t kInputNum = 6;
  (void)CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kInputNum, prim_name);
  auto infer_shape = CombinedNonMaxSuppressionInferShape(primitive, input_args);
  auto infer_type = CombinedNonMaxSuppressionInferType(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(CombinedNonMaxSuppression, prim::kPrimCombinedNonMaxSuppression,
                             CombinedNonMaxSuppressionInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
