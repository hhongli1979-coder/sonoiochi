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

#include "ops/sync_batch_norm.h"

#include <map>
#include <set>
#include <string>

#include "mindapi/src/helper.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
TypePtr SyncBatchNormInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32};
  auto x_dtype = input_args[0]->BuildType();
  auto scale_dtype = input_args[1]->BuildType();
  auto bias_dtype = input_args[2]->BuildType();
  auto mean_dtype = input_args[3]->BuildType();
  auto variance_dtype = input_args[4]->BuildType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_dtype, valid_types, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("scale_dtype", scale_dtype, valid_types, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("bias_dtype", bias_dtype, valid_types, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("mean_dtype", mean_dtype, valid_types, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("variance_dtype", variance_dtype, valid_types, prim_name);
  return x_dtype;
}

abstract::ShapePtr SyncBatchNormInferShape(const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto scale_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  auto bias_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[2]->BuildShape())[kShape];
  auto mean_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[3]->BuildShape())[kShape];
  auto variance_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[4]->BuildShape())[kShape];

  constexpr int64_t sizeEqualOne = 1;

  (void)CheckAndConvertUtils::CheckInteger("len(scale_shape)", SizeToLong(scale_shape.size()), kEqual, sizeEqualOne,
                                           prim_name);
  for (size_t i = 0; i < scale_shape.size(); i++) {
    (void)CheckAndConvertUtils::CheckInteger("scale_shape shape", SizeToLong(scale_shape[i]), kEqual,
                                             SizeToLong(bias_shape[i]), prim_name);
    (void)CheckAndConvertUtils::CheckInteger("mean_shape shape", SizeToLong(mean_shape[i]), kEqual,
                                             SizeToLong(variance_shape[i]), prim_name);
    (void)CheckAndConvertUtils::CheckInteger("mean_shape shape", SizeToLong(mean_shape[i]), kEqual,
                                             SizeToLong(scale_shape[i]), prim_name);
  }
  (void)CheckAndConvertUtils::CheckInteger("scale_shape shape[0]", SizeToLong(scale_shape[0]), kEqual,
                                           SizeToLong(x_shape[1]), prim_name);
  (void)CheckAndConvertUtils::CheckInteger("len(mean_shape)", SizeToLong(mean_shape.size()), kEqual, sizeEqualOne,
                                           prim_name);
  auto input_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape());
  auto shape = input_shape[kShape];
  MS_EXCEPTION_IF_ZERO("SyncBatchNorm input shape", shape.size());
  auto min_shape = input_shape[kMinShape];
  auto max_shape = input_shape[kMaxShape];
  auto out_shape = shape;

  if (min_shape.empty() || max_shape.empty()) {
    return std::make_shared<abstract::Shape>(out_shape);
  }
  return std::make_shared<abstract::Shape>(out_shape, min_shape, max_shape);
}
}  // namespace

MIND_API_OPERATOR_IMPL(SyncBatchNorm, BaseOperator);
AbstractBasePtr SyncBatchNormInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                   const std::vector<AbstractBasePtr> &input_args) {
  for (auto item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  return abstract::MakeAbstract(SyncBatchNormInferShape(primitive, input_args),
                                SyncBatchNormInferType(primitive, input_args));
}

void SyncBatchNorm::Init(const float epsilon, const float momentum, const std::string group, const int64_t device_num) {
  set_epsilon(epsilon);
  set_momentum(momentum);
  set_group(group);
  set_device_num(device_num);
}

void SyncBatchNorm::set_epsilon(const float epsilon) {
  CheckAndConvertUtils::CheckInRange<float>(kEpsilon, epsilon, kIncludeBoth, {0.0, 1.0}, this->name());
  (void)this->AddAttr(kEpsilon, api::MakeValue(epsilon));
}

void SyncBatchNorm::set_momentum(const float momentum) {
  CheckAndConvertUtils::CheckInRange<float>(kMomentum, momentum, kIncludeBoth, {0.0, 1.0}, this->name());
  (void)this->AddAttr(kMomentum, api::MakeValue(momentum));
}

void SyncBatchNorm::set_group(const std::string group) { (void)this->AddAttr(kGroup, api::MakeValue(group)); }

void SyncBatchNorm::set_device_num(const int64_t device_num) {
  (void)this->AddAttr(kDeviceNum, api::MakeValue(device_num));
}

REGISTER_PRIMITIVE_EVAL_IMPL(SyncBatchNorm, prim::kPrimSyncBatchNorm, SyncBatchNormInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
