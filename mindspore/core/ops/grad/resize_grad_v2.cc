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

#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "ops/grad/resize_grad_v2.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr ResizeGradV2InferShape(const PrimitivePtr &primitive,
                                          const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto grad_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  const size_t kDimSize = 4;
  if (grad_shape.size() != kDimSize) {
    MS_EXCEPTION(TypeError) << "Dim of grads must be 4, but got " << grad_shape.size();
  }
  // std::vector<int64_t> ret_shape;
  // ret_shape.push_back(grad_shape[kInputIndex0]);
  // ret_shape.push_back(grad_shape[kInputIndex1]);

  auto sizes_input = input_args[kInputIndex3]->BuildValue();
  if (!sizes_input->isa<AnyValue>() && !sizes_input->isa<None>()) {
    MS_EXCEPTION_IF_NULL(sizes_input);
    auto sizes_tensor = sizes_input->cast<tensor::TensorPtr>();
    if (sizes_tensor == nullptr) {
      MS_EXCEPTION(TypeError) << "For " << prim_name << ", the input sizes must be const Tensor.";
    }
    int64_t *sizes = reinterpret_cast<int64_t *>(sizes_tensor->data_c());
    if (sizes[kInputIndex2] == 0 || sizes[kInputIndex3] == 0){
      MS_EXCEPTION(TypeError) << "For " << prim_name << ", the value of 'sizes' " 
                              << "must be greater than 0.";
    }
    std::vector<int64_t> output_shape{grad_shape[0], grad_shape[1], sizes[2], sizes[3]};
    return std::make_shared<abstract::Shape>(output_shape);
  } else {
    ShapeVector output_shape{grad_shape[0], grad_shape[1], abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny};
    ShapeVector shape_min(output_shape);
    ShapeVector shape_max(output_shape);
    shape_min[2] = 0;
    shape_min[3] = 0;
    shape_max[2] = 10000;
    shape_max[3] = 10000;
    return std::make_shared<abstract::Shape>(output_shape, shape_min, shape_max);
  }
}

TypePtr ResizeGradV2InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  const std::set<TypePtr> valid_types = {kInt8, kInt16, kInt32, kInt64, kFloat16, kFloat32, kFloat64};
  TypePtr input_type = input_args[kInputIndex0]->BuildType();
  return CheckAndConvertUtils::CheckTypeValid("grads", input_type, valid_types, primitive->name());
}
}  // namespace

void ResizeGradV2::set_coordinate_transformation_mode(const std::string coordinate_transformation_mode) {
  (void)this->AddAttr("coordinate_transformation_mode", api::MakeValue(coordinate_transformation_mode));
}

std::string ResizeGradV2::get_coordinate_transformation_mode() const {
  auto value_ptr = GetAttr("coordinate_transformation_mode");
  return GetValue<std::string>(value_ptr);
}

void ResizeGradV2::set_mode(const std::string mode) {
  (void)this->AddAttr("mode", api::MakeValue(mode));
}

std::string ResizeGradV2::get_mode() const {
  auto value_ptr = GetAttr("mode");
  return GetValue<std::string>(value_ptr);
}

void ResizeGradV2::set_nearest_mode(const std::string nearest_mode) {
  (void)this->AddAttr("nearest_mode", api::MakeValue(nearest_mode));
}

std::string ResizeGradV2::get_nearest_mode() const {
  auto value_ptr = GetAttr("nearest_mode");
  return GetValue<std::string>(value_ptr);
}

void ResizeGradV2::set_cubic_coeff_a(const float cubic_coeff_a) {
  (void)this->AddAttr("cubic_coeff_a", api::MakeValue(cubic_coeff_a));
}

float ResizeGradV2::get_cubic_coeff_a() const {
  auto value_ptr = GetAttr("cubic_coeff_a");
  return GetValue<float>(value_ptr);
}

void ResizeGradV2::Init(const std::string coordinate_transformation_mode, const float cubic_coeff_a, 
                const std::string mode, const std::string nearest_mode) {
  this->set_coordinate_transformation_mode(coordinate_transformation_mode);
  this->set_cubic_coeff_a(cubic_coeff_a);
  this->set_mode(mode);
  this->set_nearest_mode(nearest_mode);
}

AbstractBasePtr ResizeGradV2Infer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                        const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputsNum = 4;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputsNum, primitive->name());
  auto infer_type = ResizeGradV2InferType(primitive, input_args);
  auto infer_shape = ResizeGradV2InferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_HOST_DEPENDS(kNameResizeGradV2, {3});
MIND_API_OPERATOR_IMPL(ResizeGradV2, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(ResizeGradV2, prim::kPrimResizeGradV2, ResizeGradV2Infer, nullptr, true);
}  // namespace ops
}  // namespace mindspore