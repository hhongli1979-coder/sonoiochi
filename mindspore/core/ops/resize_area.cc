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
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"


namespace mindspore {
namespace ops {
/*
abstract::ShapePtr ResizeAreaInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto images_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto size_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  const int64_t image_shape_size = 4;
  const int64_t size_shape_size = 1;
  (void)CheckAndConvertUtils::CheckInteger("images rank", SizeToLong(images_shape.size()), kEqual, image_shape_size,
                                           primitive->name());
  (void)CheckAndConvertUtils::CheckInteger("size rank", SizeToLong(size_shape.size()), kEqual, size_shape_size,
                                           primitive->name());
  return 
}

TypePtr ResizeAreaInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  const std::set<TypePtr> valid_types = {kInt8, kUInt8, kInt16, kUInt16, kInt32, kInt64, kFloat, kFloat16};
  const std::set<TypePtr> valid_types_1 = {kInt32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("images", input_args[0]->BuildType(), valid_types, prim->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("size", input_args[1]->BuildType(), valid_types_1, prim->name());
  std::vector<TypePtr> output_type = {kFloat};
  return output_type;
}
*/
AbstractBasePtr ResizeAreaInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                    const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());

  //type
  const std::set<TypePtr> valid_types = {kInt8, kUInt8, kInt16, kUInt16, kInt32, kInt64, kFloat16, kFloat32, kFloat64};
  const std::set<TypePtr> valid_types_1 = {kInt32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("images", input_args[0]->BuildType(), valid_types, primitive->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("size", input_args[1]->BuildType(), valid_types_1, primitive->name());

  //shape
  auto images_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto size_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
   /*auto size_ids = input_args[1]->BuildValue();
  MS_EXCEPTION_IF_NULL(size_ids);
  int64_t height = 0;
  int64_t width = 0;
 
  if(size_ids->isa<AnyValue>()){
    MS_EXCEPTION(ValueError) << "size_ids->isa<AnyValue>()";
  }
  if(size_ids->isa<None>()){
    MS_EXCEPTION(ValueError) << "size_ids->isa<None>()";
  }
  if (!size_ids->isa<AnyValue>()&&!size_ids->isa<None>()){
    auto size_ids_tensor = size_ids->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(size_ids_tensor);
    auto data_size = size_ids_tensor->DataSize();
    int64_t *size_ids_data = reinterpret_cast<int64_t *>(size_ids_tensor->data_c());
    height = *size_ids_data;
    width = *(size_ids_data + data_size); 
  }*/
  //auto size_tensor = input_args[1]->BuildValue()->cast<tensor::TensorPtr>();
  //auto size_value = *reinterpret_cast<int32_t *>(size_tensor->data_c());
  const int64_t image_shape_size = 4;
  const int64_t size_shape_size = 1;
  (void)CheckAndConvertUtils::CheckInteger("images rank", SizeToLong(images_shape.size()), kEqual, image_shape_size,
                                           primitive->name());
  (void)CheckAndConvertUtils::CheckInteger("size rank", SizeToLong(size_shape.size()), kEqual, size_shape_size,
                                           primitive->name());
  const int64_t max_length = 1024 * 1024 *1024;
  const int64_t height_max_length = std::min(images_shape[1] *100, max_length);
  const int64_t width_max_length = std::min(images_shape[2] *100, max_length);
  //std::vector<int64_t> output_shape = {images_shape[0], abstract::Shape::SHP_ANY, abstract::Shape::SHP_ANY, images_shape[3]};
  //ShapeVector shape_min ={images_shape[0],0,0,images_shape[3]};
  //ShapeVector shape_max={images_shape[0],9999,9999,images_shape[3]};
  ShapeVector output_shape = {images_shape[0], abstract::Shape::SHP_ANY, abstract::Shape::SHP_ANY, images_shape[3]};
  ShapeVector shape_min = {images_shape[0], 0, 0, images_shape[3]};
  ShapeVector shape_max = {images_shape[0], height_max_length, width_max_length, images_shape[3]};
  auto out_shape = std::make_shared<abstract::Shape>(output_shape, shape_min, shape_max);
  //auto infer_type = ResizeAreaInferType(primitive, input_args);
  //auto infer_shape = ResizeAreaInferShape(primitive, input_args);
  //return abstract::MakeAbstract(infer_shape, infer_type);
  return std::make_shared<abstract::AbstractTensor>(kFloat32, out_shape);
}
REGISTER_PRIMITIVE_EVAL_IMPL(ResizeArea, prim::kPrimResizeArea, ResizeAreaInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
