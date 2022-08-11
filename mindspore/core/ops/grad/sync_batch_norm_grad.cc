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

#include "ops/grad/sync_batch_norm_grad.h"

#include <memory>
#include <set>

#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
TypePtr SyncBatchNormGradInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32, kFloat64, kComplex64, kComplex128};
  auto x_dtype = input_args[0]->BuildType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_dtype, valid_types, prim->name());
  return x_dtype;
}

abstract::ShapePtr SyncBatchNormGradInferShape(const PrimitivePtr &primitive,
                                               const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  constexpr int64_t kInputSize = 1;
  auto y_backprop_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  (void)CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kEqual, kInputSize,
                                           prim_name);
  for (size_t i = 0; i < y_backprop_shape.size(); i++) {
    (void)CheckAndConvertUtils::CheckInteger("BatchNorm y_backprop_shape", SizeToLong(y_backprop_shape[i]), kEqual,
                                             SizeToLong(x_shape[i]), prim_name);
  }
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

MIND_API_OPERATOR_IMPL(SyncBatchNormGrad, BaseOperator);
AbstractBasePtr SyncBatchNormGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args) {
  for (auto item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  return abstract::MakeAbstract(SyncBatchNormGradInferShape(primitive, input_args),
                                SyncBatchNormGradInferType(primitive, input_args));
}

void SyncBatchNormGrad::Init(const float epsilon, const std::string group, const int64_t device_num) {
  set_epsilon(epsilon);
  set_group(group);
  set_device_num(device_num);
}

void SyncBatchNormGrad::set_epsilon(const float epsilon) {
  CheckAndConvertUtils::CheckInRange<float>(kEpsilon, epsilon, kIncludeBoth, {0.0, 1.0}, this->name());
  (void)this->AddAttr(kEpsilon, api::MakeValue(epsilon));
}

void SyncBatchNormGrad::set_group(const std::string group) { (void)this->AddAttr(kGroup, api::MakeValue(group)); }

void SyncBatchNormGrad::set_device_num(const int64_t device_num) {
  (void)this->AddAttr(kDeviceNum, api::MakeValue(device_num));
}

REGISTER_PRIMITIVE_EVAL_IMPL(SyncBatchNormGrad, prim::kPrimSyncBatchNormGrad, SyncBatchNormGradInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
