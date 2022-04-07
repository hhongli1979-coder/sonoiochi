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
#include "ops/resize_d.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
constexpr auto kSizes = "sizes";
constexpr auto KRoi = "roi";
constexpr auto KCoordinateTransformationMode = "coordinate_transformation_mode";

void ResizeD::set_sizes(const std::vector<int64_t> &sizes) { (void)this->AddAttr(kSizes, api::MakeValue(sizes)); }
void ResizeD::set_scales(const std::vector<float> &scales) { (void)this->AddAttr(kScales, api::MakeValue(scales)); }
void ResizeD::set_roi(const std::vector<int64_t> &roi) { (void)this->AddAttr(KRoi, api::MakeValue(roi)); }
void ResizeD::set_coordinate_transformation_mode(const std::string coordinate_transformation_mode) {
  (void)this->AddAttr(KCoordinateTransformationMode, api::MakeValue(coordinate_transformation_mode));
}
std::string ResizeD::get_coordinate_transformation_mode() const {
  return GetValue<std::string>(GetAttr(KCoordinateTransformationMode));
}
void ResizeD::set_mode(const std::string mode) { (void)this->AddAttr(kMode, api::MakeValue(mode)); }
std::string ResizeD::get_mode() const { return GetValue<std::string>(GetAttr(kMode)); }
void ResizeD::set_nearest_mode(const std::string nearest_mode) {
  (void)this->AddAttr(kNearestMode, api::MakeValue(nearest_mode));
}
std::string ResizeD::get_nearest_mode() const { return GetValue<std::string>(GetAttr(kNearestMode)); }
namespace {
abstract::ShapePtr ResizeDInferShape(const PrimitivePtr &primitive,
                                     const std::vector<abstract::AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto input_num = input_args.size();
  constexpr auto kInputNum = 1;
  if (input_num != kInputNum) {
    MS_EXCEPTION(ValueError) << "For primitive[" << prim_name << "], the number of inputs must be 1, but got "
                             << input_num;
  }

  auto x_shape_ptr = CheckAndConvertUtils::GetTensorInputShape(prim_name, input_args, 0);
  auto x_shape = x_shape_ptr->shape();
  const int64_t shape_size = 4;
  (void)CheckAndConvertUtils::CheckInteger("the dimension of input_x", SizeToLong(x_shape.size()), kEqual, shape_size,
                                           prim_name);

  const std::vector<int64_t> &sizes = GetValue<std::vector<int64_t>>(primitive->GetAttr(kSizes));
  auto sizes_size = sizes.size();
  if (sizes_size > shape_size) {
    MS_EXCEPTION(ValueError) << "For primitive[" << prim_name
                             << "], the length of sizes must be no greater than the size of the input, but got "
                             << sizes_size;
  }
  std::vector<int64_t> output_shape;
  for (auto it = x_shape.begin(); it != x_shape.end() - sizes_size; ++it) {
    output_shape.push_back(*it);
  }
  for (auto it = sizes.begin(); it != sizes.end(); ++it) {
    output_shape.push_back(*it);
  }
  return std::make_shared<abstract::Shape>(output_shape);
}

TypePtr ResizeDInferType(const PrimitivePtr &primitive, const std::vector<abstract::AbstractBasePtr> &input_args) {
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32, kFloat64};
  return CheckAndConvertUtils::CheckTensorTypeValid("x", input_args[0]->BuildType(), valid_types, primitive->name());
}
}  // namespace

void ResizeD::Init(const std::vector<int64_t> &sizes, const std::vector<float> &scales, const std::vector<int64_t> &roi,
                   const std::string coordinate_transformation_mode, const float cubic_coeff_a,
                   const int64_t exclude_outside, const std::string mode, const std::string nearest_mode,
                   const float extrapolation_value) {
  this->set_coordinate_transformation_mode(coordinate_transformation_mode);
  this->set_mode(mode);
  this->set_nearest_mode(nearest_mode);
}

MIND_API_OPERATOR_IMPL(ResizeD, BaseOperator);

AbstractBasePtr ResizeDInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                             const std::vector<abstract::AbstractBasePtr> &input_args) {
  auto infer_shape = ResizeDInferShape(primitive, input_args);
  auto infer_type = ResizeDInferType(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(ResizeD, prim::kPrimResizeD, ResizeDInfer, nullptr, true);

REGISTER_HOST_DEPENDS(kNameResizeD, {1});
}  // namespace ops
}  // namespace mindspore
