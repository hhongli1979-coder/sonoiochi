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

#include "ops/upsample_nearest_3d.h"
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "mindapi/src/helper.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr UpsampleNearest3DInferShape(const PrimitivePtr &primitive,
                                               const std::vector<AbstractBasePtr> &input_args) {
  auto op_name = primitive->name();
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  auto input_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto input_shape_ptr = input_args[kInputIndex0]->BuildShape();
  // make sure the input has {batch_rank+5}-dimensions.
  // the shape of x is (*B, N, C, D, H, W), where *B can be any dimensions.
  int64_t batch_rank = 0;
  if (primitive->HasAttr(kBatchRank)) {
    batch_rank = GetValue<int64_t>(primitive->GetAttr(kBatchRank));
  }
  const size_t kDimSize5 = 5;
  auto input_rank = input_shape.size() - batch_rank;
  if (input_rank != kDimSize5) {
    MS_EXCEPTION(ValueError) << "input_shape of UpsampleNearest3D must be 5, but got" << input_rank;
  }
  const size_t kOutputSizeDims = 3;
  const size_t kScalesDims = 3;
  auto output_size = GetValue<std::vector<int64_t>>(primitive->GetAttr("output_size"));
  auto scales = GetValue<std::vector<float>>(primitive->GetAttr("scales"));
  if (output_size.empty() && scales.empty()) {
    MS_EXCEPTION(ValueError) << "For '" << op_name << "', either output_size or scales should be defined.";
  } else if (!output_size.empty() && !scales.empty()) {
    MS_EXCEPTION(ValueError) << "For '" << op_name << "', only one of output_size or scales should be defined.";
  }
  if (!output_size.empty() && output_size.size() != kOutputSizeDims) {
    MS_EXCEPTION(ValueError) << "For '" << op_name << "', output_size must be size of 3, but got "
                             << std::to_string(output_size.size()) << ".";
  }
  if (!scales.empty() && scales.size() != kScalesDims) {
    MS_EXCEPTION(ValueError) << "For '" << op_name << "', scales must be size of 3, but got "
                             << std::to_string(scales.size()) << ".";
  }
  std::vector<int64_t> output_shape;
  // the output shape is [B*, N, C, D_out, H_out, W_out], where B* is the batch dimension (for vmap only).
  for (int64_t i = 0; i < batch_rank + SizeToLong(kDim2); i++) {
    output_shape.emplace_back(input_shape[i]);
  }
  if (output_size.empty()) {
    output_shape.emplace_back(
      static_cast<int64_t>(std::floor(input_shape[batch_rank + kInputIndex2] * scales[kInputIndex0])));
    output_shape.emplace_back(
      static_cast<int64_t>(std::floor(input_shape[batch_rank + kInputIndex3] * scales[kInputIndex1])));
    output_shape.emplace_back(
      static_cast<int64_t>(std::floor(input_shape[batch_rank + kInputIndex4] * scales[kInputIndex2])));
  } else {
    output_shape.emplace_back(output_size[kInputIndex0]);
    output_shape.emplace_back(output_size[kInputIndex1]);
    output_shape.emplace_back(output_size[kInputIndex2]);
  }
  if (input_shape_ptr->IsDynamic()) {
    return std::make_shared<abstract::Shape>(output_shape);
  }

  for (size_t i = 0; i < output_shape.size(); i++) {
    (void)CheckAndConvertUtils::CheckInteger("output shape", output_shape[i], kGreaterThan, 0, op_name);
  }
  return std::make_shared<abstract::Shape>(output_shape);
}

TypePtr UpsampleNearest3DInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32};
  TypePtr input_type = input_args[kInputIndex0]->BuildType();
  return CheckAndConvertUtils::CheckTypeValid("x", input_type, valid_types, primitive->name());
}
}  // namespace

MIND_API_OPERATOR_IMPL(UpsampleNearest3D, BaseOperator);
AbstractBasePtr UpsampleNearest3DInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputsNum = 1;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputsNum, primitive->name());
  auto infer_type = UpsampleNearest3DInferType(primitive, input_args);
  auto infer_shape = UpsampleNearest3DInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

std::vector<int64_t> UpsampleNearest3D::get_output_size_attr() const {
  auto value_ptr = this->GetAttr("output_size");
  return GetValue<std::vector<int64_t>>(value_ptr);
}

std::vector<float> UpsampleNearest3D::get_scales_attr() const {
  auto value_ptr = this->GetAttr("scales");
  return GetValue<std::vector<float>>(value_ptr);
}

REGISTER_PRIMITIVE_EVAL_IMPL(UpsampleNearest3D, prim::kPrimUpsampleNearest3D, UpsampleNearest3DInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
