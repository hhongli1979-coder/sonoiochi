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

#include "ops/grad/extract_volume_patches_grad.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
void ExtractVolumePatchesGrad::init(const std::vector<int64_t> ksizes, const std::vector<int64_t> strides,
                                    const std::string padding) {
  this->set_ksizes(ksizes);
  this->set_strides(strides);
  this->set_padding(padding);
}
void ExtractVolumePatchesGrad::set_ksizes(const std::vector<int64_t> ksizes) {
  this->AddAttr("ksizes", MakeValue(ksizes));
}
void ExtractVolumePatchesGrad::set_strides(const std::vector<int64_t> strides) {
  this->AddAttr(kStrides, MakeValue(strides));
}
void ExtractVolumePatchesGrad::set_padding(const std::string padding) { this->AddAttr(kPadding, MakeValue(padding)); }
std::vector<int64_t> ExtractVolumePatchesGrad::get_ksizes() const {
  auto value_ptr = GetAttr(kKernelSize);
  return GetValue<std::vector<int64_t>>(value_ptr);
}
std::vector<int64_t> ExtractVolumePatchesGrad::get_strides() const {
  auto value_ptr = GetAttr(kStrides);
  return GetValue<std::vector<int64_t>>(value_ptr);
}
std::string ExtractVolumePatchesGrad::get_padding() const {
  auto value_ptr = GetAttr(kPadding);
  return GetValue<std::string>(value_ptr);
}
namespace {
abstract::ShapePtr ExtractVolumePatchesGradInferShape(const PrimitivePtr &primitive,
                                                      const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  CheckAndConvertUtils::CheckInteger("input number", input_args.size(), kEqual, 3, primitive->name());
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto x_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape());
  if (x_shape_map.empty()) {
    // Scalar input, has no shape
    return std::make_shared<abstract::Shape>(std::vector<int64_t>());
  }
  auto x_shape = x_shape_map[kShape];
  return std::make_shared<abstract::Shape>(x_shape);
}
TypePtr ExtractVolumePatchesGradInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  CheckAndConvertUtils::CheckInteger("input number", input_args.size(), kEqual, 3, prim->name());
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  const std::set<TypePtr> valid_types = {kFloat16, kInt8, kUInt8};
  std::map<std::string, TypePtr> types;
  types.emplace("x", input_args[0]->BuildType());
  types.emplace("out", input_args[1]->BuildType());
  types.emplace("grad", input_args[2]->BuildType());
  return CheckAndConvertUtils::CheckScalarOrTensorTypesSame(types, valid_types, prim->name());
}
}  // namespace
AbstractBasePtr ExtractVolumePatchesGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                              const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  return abstract::MakeAbstract(ExtractVolumePatchesGradInferShape(primitive, input_args),
                                ExtractVolumePatchesGradInferType(primitive, input_args));
}
REGISTER_PRIMITIVE_EVAL_IMPL(ExtractVolumePatchesGrad, prim::kPrimExtractVolumePatchesGrad,
                             ExtractVolumePatchesGradInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
