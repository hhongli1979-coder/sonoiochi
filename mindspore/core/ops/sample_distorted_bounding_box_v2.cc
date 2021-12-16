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
#include "ops/sample_distorted_bounding_box_v2.h"

namespace mindspore {
namespace ops {
namespace {
abstract::TupleShapePtr SampleDistortedBoundingBoxV2InferShape(const PrimitivePtr &primitive,
                                                               const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();

  auto image_size_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto bounding_boxes_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  auto min_object_covered_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[2]->BuildShape())[kShape];

  auto image_size_dimension = SizeToLong(image_size_shape.size());
  auto bounding_boxes_dimension = SizeToLong(bounding_boxes_shape.size());
  auto min_object_covered_dimension = SizeToLong(min_object_covered_shape.size());

  const constexpr int kInt2 = 2;
  const constexpr int kInt3 = 3;
  const constexpr int kInt4 = 4;
  CheckAndConvertUtils::CheckInteger("image size length", image_size_shape[0], kEqual, kInt3, prim_name);
  CheckAndConvertUtils::CheckInteger("image size dimension", image_size_dimension, kEqual, 1, prim_name);

  CheckAndConvertUtils::CheckInteger("bounding boxes length", bounding_boxes_shape[kInt2], kEqual, kInt4, prim_name);
  CheckAndConvertUtils::CheckInteger("bounding boxes dimension", bounding_boxes_dimension, kEqual, kInt3, prim_name);

  CheckAndConvertUtils::CheckInteger("min object covered length", min_object_covered_shape[0], kEqual, 1, prim_name);
  CheckAndConvertUtils::CheckInteger("min object covered dimension", min_object_covered_dimension, kEqual, 1,
                                     prim_name);

  std::vector<int64_t> shape, shape_box;
  shape.push_back(kInt3);
  shape_box.push_back(1);
  shape_box.push_back(1);
  shape_box.push_back(kInt4);

  abstract::ShapePtr out_shape = std::make_shared<abstract::Shape>(shape);
  abstract::ShapePtr out_shape_box = std::make_shared<abstract::Shape>(shape_box);
  return std::make_shared<abstract::TupleShape>(
    std::vector<abstract::BaseShapePtr>{out_shape, out_shape, out_shape_box});
}

TuplePtr SampleDistortedBoundingBoxV2InferType(const PrimitivePtr &prim,
                                               const std::vector<AbstractBasePtr> &input_args) {
  const std::set<TypePtr> valid_types1 = {kUInt8, kInt8, kInt16, kInt32, kInt64};
  const std::set<TypePtr> valid_types2 = {kFloat32};

  auto image_size_type = input_args[kInputIndex0]->BuildType();
  auto bounding_boxes_type = input_args[kInputIndex1]->BuildType();
  auto min_object_covered_type = input_args[kInputIndex2]->BuildType();

  (void)CheckAndConvertUtils::CheckTensorTypeValid("image size", image_size_type, valid_types1, prim->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("bounding boxes", bounding_boxes_type, valid_types2, prim->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("min object covered", min_object_covered_type, valid_types2,
                                                   prim->name());

  return std::make_shared<Tuple>(std::vector<TypePtr>{image_size_type, image_size_type, min_object_covered_type});
}
}  // namespace

AbstractBasePtr SampleDistortedBoundingBoxV2Infer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                                  const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputsNum = 3;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputsNum, primitive->name());
  auto infer_type = SampleDistortedBoundingBoxV2InferType(primitive, input_args);
  auto infer_shape = SampleDistortedBoundingBoxV2InferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(SampleDistortedBoundingBoxV2, prim::kPrimSampleDistortedBoundingBoxV2,
                             SampleDistortedBoundingBoxV2Infer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
