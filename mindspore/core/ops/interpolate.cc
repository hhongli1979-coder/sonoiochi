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
#include "ops/interpolate.h"
#include <map>
#include <set>
#include <string>
#include "abstract/ops/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
const int64_t kInputShape0Dim = 3;
const int64_t kInputShape1Dim = 1;
abstract::ShapePtr InterpolateInferShape(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) {
  auto input_x_arg = input_args[kInputIndex0];
  auto size_arg = input_args[kInputIndex3];
  if (!input_x_arg->isa<abstract::AbstractTensor>()) {
    MS_EXCEPTION(TypeError) << "Images only support tensor!";
  }
  if (!size_arg->isa<abstract::AbstractTensor>()) {
    MS_EXCEPTION(TypeError) << "Size only support tensor!";
  }
  auto input_x_shape = input_x_arg->cast<abstract::AbstractTensorPtr>();
  MS_EXCEPTION_IF_NULL(input_x_shape);
  auto input_x_shape_value_ptr = input_x_shape->BuildValue();
  MS_EXCEPTION_IF_NULL(input_x_shape_value_ptr);
  auto input_x_type = input_x_arg->BuildType();
  MS_EXCEPTION_IF_NULL(input_x_type);
  auto input_x_type_id = input_x_type->cast<TensorTypePtr>();
  MS_EXCEPTION_IF_NULL(input_x_type_id);
  auto input_x_type_element = input_x_type_id->element();
  MS_EXCEPTION_IF_NULL(input_x_type_element);
  auto size_shape = size_arg->cast<abstract::AbstractTensorPtr>();
  MS_EXCEPTION_IF_NULL(size_shape);
  auto size_shape_value_ptr = size_shape->BuildValue();
  MS_EXCEPTION_IF_NULL(size_shape_value_ptr);
  auto size_shape_tensor = size_shape_value_ptr->cast<tensor::TensorPtr>();
  auto size_type = size_arg->BuildType();
  MS_EXCEPTION_IF_NULL(size_type);
  auto size_type_id = size_type->cast<TensorTypePtr>();
  MS_EXCEPTION_IF_NULL(size_type_id);
  auto size_type_element = size_type_id->element();
  MS_EXCEPTION_IF_NULL(size_type_element);
  auto shape0_ptr = std::make_shared<abstract::Shape>(
    CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_x_arg->BuildShape())[kShape]);
  auto shape1_ptr =
    std::make_shared<abstract::Shape>(CheckAndConvertUtils::ConvertShapePtrToShapeMap(size_arg->BuildShape())[kShape]);
  auto shape0_v = shape0_ptr->shape();
  auto shape1_v = shape1_ptr->shape();
  if (shape0_v.size() != kInputShape0Dim) {
    MS_EXCEPTION(ValueError) << "The images tensor must be a 3-D tensor. But got " << shape0_v.size() << "-D";
  }
  if (shape1_v.size() != kInputShape1Dim) {
    MS_EXCEPTION(ValueError) << "The size tensor must be a 1-D tensor. But got " << shape1_v.size() << "-D";
  }
  if (size_arg->isa<abstract::AbstractTensor>() && size_arg->BuildValue()->isa<tensor::Tensor>()) {
    auto size_shape_ptr = reinterpret_cast<int32_t *>(size_shape_tensor->data_c());
    if (size_shape_ptr[kInputIndex0] <= 0) {
      MS_EXCEPTION(ValueError) << "The size must be positive , but got " << size_shape_ptr[kInputIndex0];
    }
    std::vector<int64_t> output_shape = shape0_v;
    output_shape.pop_back();
    output_shape.push_back(size_shape_ptr[kInputIndex0]);
    return std::make_shared<abstract::Shape>(output_shape);
  } else {
    ShapeVector shape_out = shape0_v;
    shape_out.pop_back();
    ShapeVector shape_min = shape_out;
    ShapeVector shape_max = shape_out;
    shape_out.push_back(abstract::Shape::SHP_ANY);
    shape_min.push_back(0);
    shape_max.push_back(1);
    return std::make_shared<abstract::Shape>(shape_out, shape_min, shape_max);
  }
}
TypePtr InterpolateInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  if (std::any_of(input_args.begin(), input_args.end(), [](AbstractBasePtr arg) { return arg == nullptr; })) {
    MS_LOG(EXCEPTION) << "For 'Interpolate', intput args contain nullptr.";
  }
  auto prim_name = primitive->name();
  auto input_x_arg = input_args[kInputIndex0];
  auto size_arg = input_args[kInputIndex3];
  const std::set<TypePtr> valid0_types = {kInt8, kUInt8, kInt16, kUInt16, kInt32, kInt64, kFloat16, kFloat32, kFloat64};
  const std::set<TypePtr> valid1_types = {kInt64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("images", input_x_arg->BuildType(), valid0_types, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("size", size_arg->BuildType(), valid1_types, prim_name);
  return kFloat32;
}
}  // namespace

MIND_API_OPERATOR_IMPL(Interpolate, BaseOperator);

void Interpolate::set_coordinate_transformation_mode(const std::string coordinate_transformation_mode) {
  (void)this->AddAttr("coordinate_transformation_mode", api::MakeValue(coordinate_transformation_mode));
}
std::string Interpolate::get_coordinate_transformation_mode() const {
  auto value_ptr = GetAttr("coordinate_transformation_mode");
  return GetValue<std::string>(value_ptr);
}

void Interpolate::set_cubic_coeff_a(const float cubic_coeff_a) {
  (void)this->AddAttr("cubic_coeff_a", api::MakeValue(cubic_coeff_a));
}
float Interpolate::get_cubic_coeff_a() const {
  auto value_ptr = GetAttr("cubic_coeff_a");
  return GetValue<float>(value_ptr);
}

void Interpolate::set_exclude_outside(const int exclude_outside) {
  (void)this->AddAttr("exclude_outside", api::MakeValue(static_cast<int64_t>(exclude_outside)));
}
int Interpolate::get_exclude_outside() const {
  auto value_ptr = GetAttr("exclude_outside");
  return GetValue<int64_t>(value_ptr);
}

void Interpolate::set_extrapolation_value(const float extrapolation_value) {
  (void)this->AddAttr("extrapolation_value", api::MakeValue(extrapolation_value));
}
float Interpolate::get_extrapolation_value() const {
  auto value_ptr = GetAttr("extrapolation_value");
  return GetValue<float>(value_ptr);
}

void Interpolate::set_mode(const std::string mode) { (void)this->AddAttr("mode", api::MakeValue(mode)); }
std::string Interpolate::get_mode() const {
  auto value_ptr = GetAttr("mode");
  return GetValue<std::string>(value_ptr);
}

void Interpolate::set_nearest_mode(const std::string nearest_mode) {
  (void)this->AddAttr("nearest_mode", api::MakeValue(nearest_mode));
}
std::string Interpolate::get_nearest_mode() const {
  auto value_ptr = GetAttr("nearest_mode");
  return GetValue<std::string>(value_ptr);
}

void Interpolate::Init(const std::string coordinate_transformation_mode, const float cubic_coeff_a,
                       const int exclude_outside, const float extrapolation_value, const std::string mode,
                       const std::string nearest_mode) {
  this->set_coordinate_transformation_mode(coordinate_transformation_mode);
  this->set_cubic_coeff_a(cubic_coeff_a);
  this->set_exclude_outside(exclude_outside);
  this->set_extrapolation_value(extrapolation_value);
  this->set_mode(mode);
  this->set_nearest_mode(nearest_mode);
}

abstract::AbstractBasePtr InterpolateInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                           const std::vector<abstract::AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 4;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto infer_type = InterpolateInferType(primitive, input_args);
  auto infer_shape = InterpolateInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(Interpolate, prim::kPrimInterpolate, InterpolateInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
