/**
 * Copyright 2020~2022 Huawei Technologies Co., Ltd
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
#include "ops/batch_norm.h"
#include "abstract/ops/primitive_infer_map.h"
#include "utils/check_convert_utils.h"
#include "ops/op_utils.h"
#include "mindapi/src/helper.h"
#include <iostream>

namespace mindspore {
namespace ops {
MIND_API_OPERATOR_IMPL(BatchNorm, BaseOperator);
void BatchNorm::Init(const bool is_training, const float epsilon, const float momentum, const Format &format) {
  set_is_training(is_training);
  set_epsilon(epsilon);
  set_format(format);
  set_momentum(momentum);
}

void BatchNorm::set_is_training(const bool is_training) {
  (void)this->AddAttr(kIsTraining, api::MakeValue(is_training));
}

void BatchNorm::set_epsilon(const float epsilon) {
  CheckAndConvertUtils::CheckInRange<float>(kEpsilon, epsilon, kIncludeBoth, {0.0, 1.0}, this->name());
  (void)this->AddAttr(kEpsilon, api::MakeValue(epsilon));
}

void BatchNorm::set_format(const Format &format) {
  int64_t f = format;
  (void)this->AddAttr(kFormat, api::MakeValue(f));
}

void BatchNorm::set_momentum(const float momentun) {
  CheckAndConvertUtils::CheckInRange<float>(kMomentum, momentun, kIncludeBoth, {0.0, 1.0}, this->name());
  (void)this->AddAttr(kMomentum, api::MakeValue(momentun));
}

float BatchNorm::get_momentum() const {
  auto value_ptr = GetAttr(kMomentum);
  return GetValue<float>(value_ptr);
}

bool BatchNorm::get_is_training() const {
  auto value_ptr = GetAttr(kIsTraining);
  return GetValue<bool>(value_ptr);
}

float BatchNorm::get_epsilon() const {
  auto value_ptr = GetAttr(kEpsilon);
  return GetValue<float>(value_ptr);
}

Format BatchNorm::get_format() const {
  auto value_ptr = GetAttr(kFormat);
  return Format(GetValue<int64_t>(value_ptr));
}

namespace {
abstract::TupleShapePtr BatchNormInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  const auto prim_name = primitive->name();
  auto x_shape_ptr = input_args[kInputIndex0]->BuildShape();
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(x_shape_ptr)[kShape];
  auto scale_shape_ptr = input_args[kInputIndex1]->BuildShape();
  auto scale_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(scale_shape_ptr)[kShape];
  auto bias_shape_ptr = input_args[kInputIndex2]->BuildShape();
  auto bias_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(bias_shape_ptr)[kShape];
  auto mean_shape_ptr = input_args[kInputIndex3]->BuildShape();
  auto mean_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(mean_shape_ptr)[kShape];
  auto variance_shape_ptr = input_args[kInputIndex4]->BuildShape();
  auto variance_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(variance_shape_ptr)[kShape];


  (void)CheckAndConvertUtils::CheckInteger("rank of scale", SizeToLong(scale_shape.size()), kEqual, 1,
                                          prim_name);
  (void)CheckAndConvertUtils::CheckInteger("rank of bias", SizeToLong(bias_shape.size()), kEqual, 1,
                                          prim_name);
  (void)CheckAndConvertUtils::CheckInteger("rank of mean", SizeToLong(mean_shape.size()), kEqual, 1,
                                          prim_name);
  (void)CheckAndConvertUtils::CheckInteger("rank of variance", SizeToLong(variance_shape.size()), kEqual, 1,
                                          prim_name);

  if (!x_shape_ptr->IsDimUnknown() && !scale_shape_ptr->IsDynamic()) {
    auto channel = x_shape[kInputIndex1];
    if (scale_shape[kInputIndex0] != channel) {
      MS_EXCEPTION(ValueError) << "For '" << prim_name
                                << "', 'scale_dim0' and input channel should be equal, but got "
                                << scale_shape[kInputIndex0] << " and " << channel << ".";
    }
  }

  auto is_training = GetValue<bool>(primitive->GetAttr(kIsTraining));
  if (is_training && !mean_shape_ptr->IsDynamic() && !variance_shape_ptr->IsDynamic() &&
      !scale_shape_ptr->IsDynamic()) {
    if (mean_shape[0] != variance_shape[0] || variance_shape[0] != scale_shape[0] ||
        scale_shape[0] != bias_shape[0]) {
      MS_EXCEPTION(ValueError) << "For '" << prim_name
                                << "', 'scale', 'bias', 'mean', and 'variance' should have the same size, but got "
                                << scale_shape[0] << ", " << bias_shape[0]
                                << mean_shape[0] << " and " << variance_shape[0]
                                << ".";
    }
  }

  abstract::ShapePtr y_shape_ptr = std::make_shared<abstract::Shape>(x_shape);
  abstract::ShapePtr channel_shape_ptr = std::make_shared<abstract::Shape>(scale_shape);

  return std::make_shared<abstract::TupleShape>(
    std::vector<abstract::BaseShapePtr>{y_shape_ptr, channel_shape_ptr,
      channel_shape_ptr, channel_shape_ptr, channel_shape_ptr});
}

TuplePtr BatchNormInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  const std::set valid_types = {kFloat16, kFloat32};
  auto x_type = input_args[0]->BuildType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("input_x", x_type, valid_types, prim->name());

  std::map<std::string, TypePtr> types;
  auto scale_data_type = input_args[1]->BuildType();
  (void)types.emplace("scale", input_args[1]->BuildType());
  (void)types.emplace("bias", input_args[2]->BuildType());
  (void)types.emplace("mean", input_args[3]->BuildType());
  (void)types.emplace("variance", input_args[4]->BuildType());
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, prim->name());
  return std::make_shared<Tuple>(std::vector<TypePtr>{x_type, scale_data_type, scale_data_type,
    scale_data_type, scale_data_type});
}
} // namespace

abstract::AbstractBasePtr BatchNormInfer(const abstract::AnalysisEnginePtr &, 
                                       const PrimitivePtr &primitive,
                                       const std::vector<abstract::AbstractBasePtr> &input_args){
  MS_EXCEPTION_IF_NULL(primitive);
  std::cout << "infer type" << std::endl;
  auto infer_type = BatchNormInferType(primitive, input_args);
  std::cout << "infer shape" << std::endl;
  auto infer_shape = BatchNormInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(BatchNorm, prim::kPrimBatchNorm, BatchNormInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
