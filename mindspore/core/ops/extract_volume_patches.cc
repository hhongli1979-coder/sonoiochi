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

#include "ops/extract_volume_patches.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
void ExtractVolumePatches::init(const std::vector<int64_t> ksizes, const std::vector<int64_t> strides,
                                const std::string padding) {
  this->set_ksizes(ksizes);
  this->set_strides(strides);
  this->set_padding(padding);
}
void ExtractVolumePatches::set_ksizes(const std::vector<int64_t> ksizes) { this->AddAttr("ksizes", MakeValue(ksizes)); }
void ExtractVolumePatches::set_strides(const std::vector<int64_t> strides) {
  this->AddAttr(kStrides, MakeValue(strides));
}
void ExtractVolumePatches::set_padding(const std::string padding) { this->AddAttr(kPadding, MakeValue(padding)); }
std::vector<int64_t> ExtractVolumePatches::get_ksizes() const {
  auto value_ptr = GetAttr(kKernelSize);
  return GetValue<std::vector<int64_t>>(value_ptr);
}
std::vector<int64_t> ExtractVolumePatches::get_strides() const {
  auto value_ptr = GetAttr(kStrides);
  return GetValue<std::vector<int64_t>>(value_ptr);
}
std::string ExtractVolumePatches::get_padding() const {
  auto value_ptr = GetAttr(kPadding);
  return GetValue<std::string>(value_ptr);
}
namespace {
abstract::ShapePtr ExtractVolumePatchesInferShape(const PrimitivePtr &primitive,
                                                  const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  CheckAndConvertUtils::CheckInteger("input number", input_args.size(), kEqual, 1, primitive->name());
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }

  auto x_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape());
  if (x_shape_map.empty()) {
    // Scalar input, has no shape
    return std::make_shared<abstract::Shape>(std::vector<int64_t>());
  }

  std::vector<int64_t> ksizes = GetValue<std::vector<int64_t>>(primitive->GetAttr("ksizes"));
  auto strides = GetValue<std::vector<int64_t>>(primitive->GetAttr(kStrides));
  auto padding = GetValue<std::string>(primitive->GetAttr(kPadding));
  auto k_d = ksizes[2];
  auto k_h = ksizes[3];
  auto k_w = ksizes[4];
  auto x_shape = x_shape_map[kShape];
  auto x_n = x_shape[0];
  auto x_c = x_shape[1];
  auto x_d = x_shape[2];
  auto x_h = x_shape[3];
  auto x_w = x_shape[4];
  auto s_d = strides[2];
  auto s_h = strides[3];
  auto s_w = strides[4];
  std::vector<int64_t> y_shape(5);
  y_shape[0] = x_n;
  y_shape[1] = k_d * k_h * k_w * x_c;
  if (padding == "VALID") {
    y_shape[2] = 1 + (x_d - k_d) / s_d;
    y_shape[3] = 1 + (x_h - k_h) / s_h;
    y_shape[4] = 1 + (x_w - k_w) / s_w;
  } else {
    y_shape[2] = (x_d + s_d - 1) / s_d;
    y_shape[3] = (x_h + s_h - 1) / s_h;
    y_shape[4] = (x_w + s_w - 1) / s_w;
  }
  return std::make_shared<abstract::Shape>(y_shape);
}
TypePtr ExtractVolumePatchesInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  CheckAndConvertUtils::CheckInteger("input number", input_args.size(), kEqual, 1, prim->name());
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  const std::set<TypePtr> valid_types = {kFloat16, kInt8, kUInt8};
  return CheckAndConvertUtils::CheckTensorTypeValid("x", input_args[0]->BuildType(), valid_types, prim->name());
}
}  // namespace
AbstractBasePtr ExtractVolumePatchesInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                          const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  return abstract::MakeAbstract(ExtractVolumePatchesInferShape(primitive, input_args),
                                ExtractVolumePatchesInferType(primitive, input_args));
}
REGISTER_PRIMITIVE_EVAL_IMPL(ExtractVolumePatches, prim::kPrimExtractVolumePatches, ExtractVolumePatchesInfer, nullptr,
                             true);
}  // namespace ops
}  // namespace mindspore
