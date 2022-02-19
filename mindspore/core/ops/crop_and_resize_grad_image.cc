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

#include "ops/crop_and_resize_grad_image.h"

#include <set>
#include <memory>
#include <algorithm>
#include <cmath>

#include "utils/check_convert_utils.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
void CropAndResizeGradImage::Init(ResizeMethod method) { this->set_method(method); }

void CropAndResizeGradImage::set_method(ResizeMethod method) {
  auto swi = (int64_t)method;
  (void)this->AddAttr(kMethod, MakeValue(swi));
}

ResizeMethod CropAndResizeGradImage::get_method() const {
  auto value_ptr = GetAttr(kMethod);
  return ResizeMethod(GetValue<int64_t>(value_ptr));
}

namespace {
constexpr size_t kInputNums = 4;
constexpr size_t kGrads = 0;
constexpr size_t kGradsShapeLen = 4;
constexpr size_t kHeight = 1;
constexpr size_t kWidth = 2;
constexpr size_t kDepth = 3;
constexpr size_t kImagesSize = 3;
constexpr size_t kImageSizeShapeLen = 1;
constexpr size_t kBoxes = 1;
constexpr size_t kBoxesShapeLen = 2;
constexpr size_t kCoordinateLen = 4;
constexpr size_t kBoxIndex = 2;
constexpr size_t kBoxIndShapeLen = 1;
constexpr int64_t KMaxshapeDim0 = 16;
constexpr int64_t KMaxshapeNum = 2;
abstract::ShapePtr CropAndResizeGradImageInferShape(const PrimitivePtr &primitive,
                                                    const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();

  auto input_shape0 = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kGrads]->BuildShape())[kShape];
  (void)CheckAndConvertUtils::CheckInteger("grads rank", SizeToLong(input_shape0.size()), kEqual, kGradsShapeLen,
                                           prim_name);

  auto input_shape1 = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kBoxes]->BuildShape())[kShape];
  (void)CheckAndConvertUtils::CheckInteger("boxes rank", SizeToLong(input_shape1.size()), kEqual, kBoxesShapeLen,
                                           prim_name);
  (void)CheckAndConvertUtils::CheckInteger("shape[1] of boxes", SizeToLong(input_shape1[1]), kEqual, kCoordinateLen,
                                           prim_name);

  auto input_shape2 = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kBoxIndex]->BuildShape())[kShape];
  (void)CheckAndConvertUtils::CheckInteger("box_index rank", SizeToLong(input_shape2.size()), kEqual, kBoxIndShapeLen,
                                           prim_name);

  auto input_shape3 = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kImagesSize]->BuildShape())[kShape];
  (void)CheckAndConvertUtils::CheckInteger("image_size rank", SizeToLong(input_shape3.size()), kEqual,
                                           kImageSizeShapeLen, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("length of image_size", SizeToLong(input_shape3[0]), kEqual, kGradsShapeLen,
                                           prim_name);

  if (input_shape0[kHeight] <= 0 || input_shape0[kWidth] <= 0) {
    MS_EXCEPTION(ValueError) << "the height and width of grads must be over 0.";
  }
  if (input_shape0[kDepth] <= 0) {
    MS_EXCEPTION(ValueError) << "the depth of grads must be over 0.";
  }
  if (input_shape0[0] != input_shape1[0] || input_shape2[0] != input_shape1[0]) {
    MS_EXCEPTION(ValueError) << "the first dimension of the tensor in {grads, boxes, box_index} must be equal.";
  }
  // Infer max shape of output
  auto dtype_value = primitive->GetAttr("T");
  auto output_type = dtype_value->cast<TypePtr>();
  auto type_size = GetTypeByte(output_type);
  const uint64_t kMaxSize = static_cast<uint64_t>(1u << 31u);  // 2G
  uint64_t kMaxLen = 0;
  if (type_size > 0) {
    kMaxLen = kMaxSize / type_size;
  } else {
    MS_EXCEPTION(ValueError) << "the value of T is incorrect.";
  }
  int64_t maxshape_dim0 = KMaxshapeDim0;
  int64_t maxshape_dim1 = 0;
  int64_t maxshape_dim2 = 0;
  if (output_type == kFloat32) {
    maxshape_dim0 *= KMaxshapeNum;
  }
  maxshape_dim2 = sqrt(kMaxLen / maxshape_dim0);
  maxshape_dim1 = maxshape_dim2 / input_shape0[kDepth];

  ShapeVector output_shape = {abstract::Shape::SHP_ANY, abstract::Shape::SHP_ANY, abstract::Shape::SHP_ANY,
                              input_shape0[kDepth]};
  ShapeVector shape_min = {1, 1, 1, input_shape0[kDepth]};
  ShapeVector shape_max = {maxshape_dim0, maxshape_dim1, maxshape_dim2, input_shape0[kDepth]};
  return std::make_shared<abstract::Shape>(output_shape, shape_min, shape_max);
}

TypePtr CropAndResizeGradImageInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  (void)CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputNums, prim_name);

  const std::set<TypePtr> valid_types = {kFloat16, kFloat32, kFloat64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("grads", input_args[kGrads]->BuildType(), {kFloat32}, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("boxes", input_args[kBoxes]->BuildType(), {kFloat32}, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("box_index", input_args[kBoxIndex]->BuildType(), {kInt32},
                                                   prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("image_size", input_args[kImagesSize]->BuildType(), {kInt32},
                                                   prim_name);
  auto out_T = prim->GetAttr("T")->cast<TypePtr>();
  CheckAndConvertUtils::CheckSubClass("T", out_T, valid_types, prim_name);
  return out_T;
}
}  // namespace

AbstractBasePtr CropAndResizeGradImageInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                            const std::vector<AbstractBasePtr> &input_args) {
  auto type = CropAndResizeGradImageInferType(primitive, input_args);
  auto shape = CropAndResizeGradImageInferShape(primitive, input_args);
  return abstract::MakeAbstract(shape, type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(CropAndResizeGradImage, prim::kPrimCropAndResizeGradImage, CropAndResizeGradImageInfer,
                             nullptr, true);
}  // namespace ops
}  // namespace mindspore
