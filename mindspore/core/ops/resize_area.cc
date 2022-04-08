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
#include "ops/resize_area.h"
#include <cmath>
#include <algorithm>
#include <memory>
#include <set>
#include <string>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr ResizeAreaInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  constexpr int64_t size_num = 2;
  constexpr int64_t indexid2 = 2;
  constexpr int64_t indexid3 = 3;
  constexpr int64_t image_shape_size = 4;
  constexpr int64_t size_shape_size = 1;

  auto input1_shape = input_args[1]->cast<abstract::AbstractTensorPtr>();
  MS_EXCEPTION_IF_NULL(input1_shape);
  auto input1_shape_value_ptr = input1_shape->BuildValue();
  MS_EXCEPTION_IF_NULL(input1_shape_value_ptr);
  auto input1_shape_tensor = input1_shape_value_ptr->cast<tensor::TensorPtr>();

  auto images_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto size_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  (void)CheckAndConvertUtils::CheckInteger("images rank", SizeToLong(images_shape.size()), kEqual, image_shape_size,
                                           primitive->name());
  (void)CheckAndConvertUtils::CheckInteger("size rank", SizeToLong(size_shape.size()), kEqual, size_shape_size,
                                           primitive->name());
  (void)CheckAndConvertUtils::CheckInteger("input1 num", SizeToLong(size_shape[0]), kEqual, size_num,
                                           primitive->name());

  if (!input_args[1]->BuildValue()->isa<AnyValue>() && !input_args[1]->BuildValue()->isa<None>()) {
    auto input1_shape_ptr = reinterpret_cast<int32_t *>(input1_shape_tensor->data_c());
    // MS_EXCEPTION(ValueError) << "-------size is ok--------"<< input_args[1]->BuildValue()->isa<AnyValue>();
    if (input1_shape_ptr[0] <= 0 || input1_shape_ptr[1] <= 0) {
      MS_EXCEPTION(ValueError) << "The size must be positive "
                               << ", but got " << input1_shape_ptr[0] << " , " << input1_shape_ptr[1];
    }
    std::vector<int64_t> output_shape;
    for (auto i = 0; i <= indexid3; ++i) {
      if (i == 0 || i == indexid3) {
        output_shape.push_back(images_shape[i]);
      } else {
        output_shape.push_back(input1_shape_ptr[i - 1]);
      }
    }
    return std::make_shared<abstract::Shape>(output_shape);
  } else {
    // MS_EXCEPTION(ValueError) << "-------size is not ok--------"<< input_args[1]->BuildValue()->isa<AnyValue>();
    auto type_size = GetTypeByte(kFloat32);
    const int32_t kMaxSize = 1u << 31u;  // 2G
    const int64_t kMaxLen =
      static_cast<int64_t>(std::sqrt(kMaxSize / (type_size * images_shape[0] * images_shape[indexid3])));
    int64_t height_max_length = std::min(images_shape[1] * 100, kMaxLen);
    int64_t width_max_length = std::min(images_shape[indexid2] * 100, kMaxLen);
    ShapeVector out_shape = {images_shape[0], abstract::Shape::SHP_ANY, abstract::Shape::SHP_ANY,
                             images_shape[indexid3]};
    ShapeVector shape_min = {images_shape[0], 0, 0, images_shape[indexid3]};
    ShapeVector shape_max = {images_shape[0], height_max_length, width_max_length, images_shape[indexid3]};
    return std::make_shared<abstract::Shape>(out_shape, shape_min, shape_max);
  }
}
TypePtr ResizeAreaInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  return kFloat32;
}
}  // namespace

MIND_API_BASE_IMPL(ResizeArea, PrimitiveC, BaseOperator);
AbstractBasePtr ResizeAreaInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  const std::set<TypePtr> valid_types = {kInt8, kUInt8, kInt16, kUInt16, kInt32, kInt64, kFloat16, kFloat32, kFloat64};
  const std::set<TypePtr> valid_types_1 = {kInt32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("images", input_args[0]->BuildType(), valid_types,
                                                   primitive->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("size", input_args[1]->BuildType(), valid_types_1,
                                                   primitive->name());
  auto infer_shape = ResizeAreaInferShape(primitive, input_args);
  auto infer_type = ResizeAreaInferType(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(ResizeArea, prim::kPrimResizeArea, ResizeAreaInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
