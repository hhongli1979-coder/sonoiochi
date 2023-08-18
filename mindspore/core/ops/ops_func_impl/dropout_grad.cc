/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#include "ops/ops_func_impl/dropout_grad.h"
#include <vector>
#include "utils/check_convert_utils.h"
#include "ops/op_utils.h"
#include "abstract/dshape.h"
#include "ops/op_name.h"
#include "utils/shape_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr DropoutGradFuncImpl::InferShape(const PrimitivePtr &primitive,
                                             const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kIndex0]);
  auto x_shape = input_args[kIndex0]->GetShape();
  MS_EXCEPTION_IF_NULL(x_shape);
  return x_shape->Clone();
}

TypePtr DropoutGradFuncImpl::InferType(const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args) const {
  auto prim_name = primitive->name();
  MS_EXCEPTION_IF_NULL(input_args[kIndex0]);
  MS_EXCEPTION_IF_NULL(input_args[kIndex1]);
  auto x_type = input_args[kIndex0]->GetType();
  auto mask_type = input_args[kIndex1]->GetType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("mask", mask_type, {kTensorType}, prim_name);
  MS_EXCEPTION_IF_NULL(x_type);
  return x_type->Clone();
}

int32_t DropoutGradFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                             const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex2]);
  auto keep_prob_value = input_args[kInputIndex2]->GetValue();
  auto keep_prob = GetValue<float>(keep_prob_value);
  MS_CHECK_VALUE(
    0.0 < keep_prob && keep_prob <= 1.0,
    CheckAndConvertUtils::FormatCheckInRangeMsg("value of 'keep_prob'", keep_prob, kIncludeRight, {0, 1}, primitive));
  return OP_CHECK_SUCCESS;
}
}  // namespace ops
}  // namespace mindspore
