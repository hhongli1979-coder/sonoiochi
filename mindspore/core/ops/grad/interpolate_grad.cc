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
#include "ops/grad/interpolate_grad.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr InterpolateGradInferShape(const PrimitivePtr &primitive,
                                             const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto grad_shape_ptr = CheckAndConvertUtils::GetTensorInputShape(prim_name, input_args, 0);
  auto grad_shape = grad_shape_ptr->shape();
  auto size_ptr = input_args[1]->BuildValue();
  MS_EXCEPTION_IF_NULL(size_ptr);
  std::vector<int64_t> size_v = GetValue<std::vector<int64_t>>(size_ptr);
  std::vector<int64_t> ret_shape;
  ret_shape.push_back(grad_shape[0]);
  ret_shape.push_back(grad_shape[1]);
  ret_shape.insert(ret_shape.end(), size_v.begin(), size_v.end());
  if (grad_shape_ptr->IsDynamic()) {
    auto grad_min_shape = grad_shape_ptr->min_shape();
    std::vector<int64_t> ret_min_shape;
    ret_min_shape.push_back(grad_min_shape[0]);
    ret_min_shape.push_back(grad_min_shape[1]);
    ret_min_shape.insert(ret_min_shape.end(), size_v.begin(), size_v.end());
    auto grad_max_shape = grad_shape_ptr->max_shape();
    std::vector<int64_t> ret_max_shape;
    ret_max_shape.push_back(grad_max_shape[0]);
    ret_max_shape.push_back(grad_max_shape[1]);
    ret_max_shape.insert(ret_max_shape.end(), size_v.begin(), size_v.end());
    return std::make_shared<abstract::Shape>(ret_shape, ret_min_shape, ret_max_shape);
  }
  return std::make_shared<abstract::Shape>(ret_shape);
}

TypePtr InterpolateGradInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  return input_args[0]->BuildType();
}
}  // namespace

void InterpolateGrad::set_coordinate_transformation_mode(const std::string coordinate_transformation_mode) {
  (void)this->AddAttr("coordinate_transformation_mode", api::MakeValue(coordinate_transformation_mode));
}
std::string InterpolateGrad::get_coordinate_transformation_mode() const {
  auto value_ptr = GetAttr("coordinate_transformation_mode");
  return GetValue<std::string>(value_ptr);
}

void InterpolateGrad::set_cubic_coeff_a(const float cubic_coeff_a) {
  (void)this->AddAttr("cubic_coeff_a", api::MakeValue(cubic_coeff_a));
}
float InterpolateGrad::get_cubic_coeff_a() const {
  auto value_ptr = GetAttr("cubic_coeff_a");
  return GetValue<float>(value_ptr);
}

void InterpolateGrad::set_exclude_outside(const int exclude_outside) {
  (void)this->AddAttr("exclude_outside", api::MakeValue(exclude_outside));
}
int InterpolateGrad::get_exclude_outside() const {
  auto value_ptr = GetAttr("exclude_outside");
  return GetValue<int32_t>(value_ptr);
}

void InterpolateGrad::set_extrapolation_value(const float extrapolation_value) {
  (void)this->AddAttr("extrapolation_value", api::MakeValue(extrapolation_value));
}
float InterpolateGrad::get_extrapolation_value() const {
  auto value_ptr = GetAttr("extrapolation_value");
  return GetValue<float>(value_ptr);
}

void InterpolateGrad::set_mode(const std::string mode) { (void)this->AddAttr("mode", api::MakeValue(mode)); }
std::string InterpolateGrad::get_mode() const {
  auto value_ptr = GetAttr("mode");
  return GetValue<std::string>(value_ptr);
}

void InterpolateGrad::set_nearest_mode(const std::string nearest_mode) {
  (void)this->AddAttr("nearest_mode", api::MakeValue(nearest_mode));
}
std::string InterpolateGrad::get_nearest_mode() const {
  auto value_ptr = GetAttr("nearest_mode");
  return GetValue<std::string>(value_ptr);
}

void InterpolateGrad::Init(const std::string coordinate_transformation_mode = "align_corners",
                           const float cubic_coeff_a = -0.75, const int exclude_outside = 0,
                           const float extrapolation_value = 0.0, const std::string mode = "linear",
                           const std::string nearest_mode = "round_prefer_floor") {
  this->set_coordinate_transformation_mode(coordinate_transformation_mode);
  this->set_cubic_coeff_a(cubic_coeff_a);
  this->set_exclude_outside(exclude_outside);
  this->set_extrapolation_value(extrapolation_value);
  this->set_mode(mode);
  this->set_nearest_mode(nearest_mode);
}

MIND_API_OPERATOR_IMPL(InterpolateGrad, BaseOperator);
AbstractBasePtr InterpolateGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                     const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  const int64_t input_num = 2;
  (void)CheckAndConvertUtils::CheckInteger("infer", SizeToLong(CheckAndConvertUtils::GetRemoveMonadAbsNum(input_args)),
                                           kEqual, input_num, prim_name);
  return abstract::MakeAbstract(InterpolateGradInferShape(primitive, input_args),
                                InterpolateGradInferType(primitive, input_args));
}
REGISTER_PRIMITIVE_EVAL_IMPL(InterpolateGrad, prim::kPrimInterpolateGrad, InterpolateGradInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
