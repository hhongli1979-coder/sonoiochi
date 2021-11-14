/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include "ops/resize_area.h"

#include <algorithm>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
AbstractBasePtr ResizeAreaInfer(
    const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
    const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num,
                                       primitive->name());

  // type
  const std::set<TypePtr> valid_types = {kInt8,    kUInt8,   kInt16,
                                         kUInt16,  kInt32,   kInt64,
                                         kFloat16, kFloat32, kFloat64};
  const std::set<TypePtr> valid_types_1 = {kInt32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid(
      "images", input_args[0]->BuildType(), valid_types, primitive->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid(
      "size", input_args[1]->BuildType(), valid_types_1, primitive->name());

  // shape
  auto images_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(
      input_args[0]->BuildShape())[kShape];
  auto size_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(
      input_args[1]->BuildShape())[kShape];
  const int64_t image_shape_size = 4;
  const int64_t size_shape_size = 1;
  (void)CheckAndConvertUtils::CheckInteger(
      "images rank", SizeToLong(images_shape.size()), kEqual, image_shape_size,
      primitive->name());
  (void)CheckAndConvertUtils::CheckInteger(
      "size rank", SizeToLong(size_shape.size()), kEqual, size_shape_size,
      primitive->name());
  const int64_t max_length = 1024 * 1024 * 1024;
  const int64_t height_max_length = std::min(images_shape[1] * 100, max_length);
  const int64_t width_max_length = std::min(images_shape[2] * 100, max_length);
  ShapeVector output_shape = {images_shape[0], abstract::Shape::SHP_ANY,
                              abstract::Shape::SHP_ANY, images_shape[3]};
  ShapeVector shape_min = {images_shape[0], 0, 0, images_shape[3]};
  ShapeVector shape_max = {images_shape[0], height_max_length, width_max_length,
                           images_shape[3]};
  auto out_shape =
      std::make_shared<abstract::Shape>(output_shape, shape_min, shape_max);
  return std::make_shared<abstract::AbstractTensor>(kFloat32, out_shape);
}
REGISTER_PRIMITIVE_EVAL_IMPL(ResizeArea, prim::kPrimResizeArea, ResizeAreaInfer,
                             nullptr, true);
}  // namespace ops
}  // namespace mindspore
