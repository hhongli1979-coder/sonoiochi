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
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
const int64_t kInputDimension0 = 4;
const int64_t kInputDimension1 = 3;
const int64_t kDimsize = 4;
const int64_t kInputs = 6;
abstract::TupleShapePtr CombinedNonMaxSuppressionInferShape(const PrimitivePtr &primitive,
                                                            const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  auto input0_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto input1_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
  auto input2_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex2]->BuildShape())[kShape];
  auto input3_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex3]->BuildShape())[kShape];
  auto input4_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex4]->BuildShape())[kShape];
  auto input5_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex5]->BuildShape())[kShape];
  (void)CheckAndConvertUtils::CheckInteger("boxes dim", input0_shape.size(), kEqual, kInputDimension0, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("scores dim", input1_shape.size(), kEqual, kInputDimension1, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("max_output_size_per_class dim", input2_shape.size(), kEqual, 0, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("max_total_size dim", input3_shape.size(), kEqual, 0, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("iou_threshold", input4_shape.size(), kEqual, 0, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("score_threshold", input5_shape.size(), kEqual, 0, prim_name);
  if (input0_shape[0] != input1_shape[0]) {
    MS_EXCEPTION(ValueError) << "For " << prim_name << ", the boxes's 1st dim must be same with the scores's"
                             << " 1st dim, but got" << input0_shape[0] << " and " << input1_shape[0] << ".";
  }
  if (input0_shape[1] != input1_shape[1]) {
    MS_EXCEPTION(ValueError) << "For " << prim_name << ", the boxes's 2nd dim must be same with the scores's"
                             << " 2nd dim, but got" << input0_shape[1] << " and " << input1_shape[1] << ".";
  }
  if (input0_shape[kInputIndex2] != input1_shape[kInputIndex2] && input0_shape[kInputIndex2] != 1) {
    MS_EXCEPTION(ValueError) << "For " << prim_name
                             << ", the boxes's 3rd dim is must be same with the scores's 3rd dim or 1, but got "
                             << input0_shape[kInputIndex2] << ".";
  }
  if (input0_shape[kInputIndex3] != kDimsize) {
    MS_EXCEPTION(ValueError) << "For " << prim_name << ", the boxes's 4th dim must be equal to 4, but got"
                             << input0_shape[kInputIndex3] << ".";
  }
  for (int i = 0; i < kInputs; i++) {
    if (!input_args[i]->isa<abstract::AbstractTensor>()) {
      MS_EXCEPTION(TypeError) << "For " << prim_name << " input" << i << " only support tensor!";
    }
  }

  auto max_length_ptr = primitive->GetAttr("max_length");
  auto pad_per_class_ptr = primitive->GetAttr("pad_per_class");
  auto num_class = input0_shape[kInputIndex2];
  MS_EXCEPTION_IF_NULL(max_length_ptr);
  MS_EXCEPTION_IF_NULL(pad_per_class_ptr);
  int64_t max_length = GetValue<int64_t>(max_length_ptr);
  bool pad_per_class = GetValue<bool>(pad_per_class_ptr);

  auto input2 = input_args[2]->cast<abstract::AbstractTensorPtr>();
  MS_EXCEPTION_IF_NULL(input2);
  auto input2_shape_value_ptr = input2->BuildValue();
  MS_EXCEPTION_IF_NULL(input2_shape_value_ptr);
  auto input2_tensor = input2_shape_value_ptr->cast<tensor::TensorPtr>();

  auto input3 = input_args[3]->cast<abstract::AbstractTensorPtr>();
  MS_EXCEPTION_IF_NULL(input3);
  auto input3_shape_value_ptr = input3->BuildValue();
  MS_EXCEPTION_IF_NULL(input3_shape_value_ptr);
  auto input3_tensor = input3_shape_value_ptr->cast<tensor::TensorPtr>();
  if (!input_args[kInputIndex3]->BuildValue()->isa<AnyValue>() &&
      !input_args[kInputIndex3]->BuildValue()->isa<None>()) {
    auto max_output_size_per_class = *(reinterpret_cast<int32_t *>(input2_tensor->data_c()));
    auto max_total_size = *(reinterpret_cast<int32_t *>(input3_tensor->data_c()));
    auto num_detection = max_total_size;
    if (pad_per_class) {
      num_detection = std::min(max_total_size, max_output_size_per_class * static_cast<int32_t>(num_class));
    }
    if (num_detection > max_length) {
      MS_EXCEPTION(ValueError) << "For CombinedNonMaxSuppression, the number of elements of output must be less than"
                               << "max length: " << max_length << ", but got " << num_detection
                               << "! The shape of output should be reduced or max_length should be increased.";
    }
    int64_t bs = input0_shape[0];

    ShapeVector shape1 = {bs, num_detection, 4};
    ShapeVector shape2 = {bs, num_detection};
    ShapeVector shape3 = {bs, num_detection};
    ShapeVector shape4 = {bs};
    auto out1 = std::make_shared<abstract::Shape>(shape1);
    auto out2 = std::make_shared<abstract::Shape>(shape2);
    auto out3 = std::make_shared<abstract::Shape>(shape3);
    auto out4 = std::make_shared<abstract::Shape>(shape4);
    return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{out1, out2, out3, out4});
  } else {
    const int64_t input_shapes = static_cast<int64_t>(std::pow(max_length, 1.0 / input0_shape[0]));
    auto anyshape = abstract::Shape::SHP_ANY;
    ShapeVector nmsed_boxes_shape = {anyshape, anyshape, anyshape};
    ShapeVector max_nmsed_boxes_shape = {input_shapes, input_shapes, input_shapes};
    ShapeVector min_nmsed_boxes_shape = {0, 0, 0};

    auto shape1 = std::make_shared<abstract::Shape>(nmsed_boxes_shape, min_nmsed_boxes_shape, max_nmsed_boxes_shape);
    ShapeVector nmsed_scores_shape = {anyshape, anyshape};
    ShapeVector max_nmsed_scores_shape = {input_shapes, input_shapes};
    ShapeVector min_nmsed_scores_shape = {0, 0, 0};

    auto shape2 = std::make_shared<abstract::Shape>(nmsed_scores_shape, min_nmsed_scores_shape, max_nmsed_scores_shape);
    ShapeVector nmsed_class_shape = {anyshape, anyshape};
    ShapeVector max_nmsed_class_shape = {input_shapes, input_shapes};
    ShapeVector min_nmsed_class_shape = {0, 0};

    auto shape3 = std::make_shared<abstract::Shape>(nmsed_class_shape, min_nmsed_class_shape, max_nmsed_class_shape);
    ShapeVector valid_detection = {anyshape};
    auto shape4 = std::make_shared<abstract::Shape>(valid_detection);

    return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{shape1, shape2, shape3, shape4});
  }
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
  return std::make_shared<Tuple>(
    std::vector<TypePtr>{std::make_shared<TensorType>(kFloat32), std::make_shared<TensorType>(kFloat32),
                         std::make_shared<TensorType>(kFloat32), std::make_shared<TensorType>(kInt32)});
}
}  // namespace
MIND_API_OPERATOR_IMPL(CombinedNonMaxSuppression, BaseOperator);
AbstractBasePtr CombinedNonMaxSuppressionInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                               const std::vector<AbstractBasePtr> &input_args) {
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
