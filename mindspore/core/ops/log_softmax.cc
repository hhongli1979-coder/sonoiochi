/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "ops/log_softmax.h"
#include <math.h>
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/abstract_value.h"
#include "abstract/param_validator.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
void LogSoftmax::Init(const int64_t axis) { this->AddAttr(kAxis, MakeValue(axis)); }

AbstractBasePtr LogSoftmaxInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  CheckAndConvertUtils::CheckInteger("log_softmax_infer", input_args.size(), kEqual, 1, prim_name);

  // Infer shape
  auto logits_shape =
    CheckAndConvertUtils::ConvertShapePtrToShape("logits_shape", input_args[0]->BuildShape(), prim_name);
  auto rank = logits_shape.size();
  auto axis = std::abs(GetValue<int64_t>(primitive->GetAttr(kAxis)));
  CheckAndConvertUtils::CheckInRange("logits rank", rank, kIncludeLeft, {-axis, axis}, prim_name);
  auto infer_shape = std::make_shared<abstract::Shape>(logits_shape);

  // Infer dtype
  auto logits_type = input_args[0]->BuildType();
  const std::set<TypeId> valid_types = {kNumberTypeFloat, kNumberTypeFloat16, kNumberTypeFloat32, kNumberTypeFloat64};
  CheckAndConvertUtils::CheckTensorTypeValid("logits_type", logits_type, valid_types, prim_name);
  auto tensor_type = logits_type->cast<TensorTypePtr>();
  MS_EXCEPTION_IF_NULL(tensor_type);
  auto element = tensor_type->element();
  MS_EXCEPTION_IF_NULL(element);
  auto infer_type = std::make_shared<TensorType>(TypeIdToType(element->type_id()));

  return std::make_shared<abstract::AbstractTensor>(infer_type, infer_shape->shape());
}
REGISTER_PRIMITIVE_EVAL_IMPL(LogSoftmax, prim::kPrimLogSoftmax, LogSoftmaxInfer);
REGISTER_PRIMITIVE_C(kNameLogSoftmax, LogSoftmax);
}  // namespace ops
}  // namespace mindspore
