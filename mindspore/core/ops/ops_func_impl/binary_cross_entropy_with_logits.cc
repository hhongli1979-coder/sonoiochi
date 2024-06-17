/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "ops/ops_func_impl/binary_cross_entropy_with_logits.h"
#include <algorithm>
#include <memory>
#include <set>
#include <utility>
#include "ops/op_utils.h"
#include "utils/ms_context.h"
#include "utils/check_convert_utils.h"
#include "mindapi/base/types.h"
#include "ops/ops_func_impl/simple_infer.h"

namespace mindspore {
namespace ops {
TypePtr BCEWithLogitsLossFuncImpl::InferType(const PrimitivePtr &primitive,
                                             const std::vector<abstract::AbstractBasePtr> &input_args) const {
  auto target_type = input_args[kInputIndex1]->GetType();
  return target_type;
}

BaseShapePtr BCEWithLogitsLossFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                   const std::vector<abstract::AbstractBasePtr> &input_args) const {
  auto input_shape_ptr = input_args[kInputIndex0]->GetShape();

  auto reduction = GetScalarValue<int64_t>(input_args[kInputIndex4]->BuildValue());
  if (reduction.has_value() && static_cast<Reduction>(reduction.value()) == Reduction::NONE) {
    return input_shape_ptr->Clone();
  }

  return std::make_shared<abstract::Shape>(ShapeVector{});
}

ShapeArray BCEWithLogitsLossFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                 const ValuePtrList &input_values) const {
  const auto &x_tensor = input_values[kIndex0]->cast<tensor::BaseTensorPtr>();
  MS_EXCEPTION_IF_NULL(x_tensor);
  auto x_shape_vector = x_tensor->shape();

  const auto &reduction = input_values[kIndex4]->cast<Int64ImmPtr>();
  MS_EXCEPTION_IF_NULL(reduction);
  auto reduction_value = reduction->value();
  if (static_cast<Reduction>(reduction_value) == Reduction::NONE) {
    return {x_shape_vector};
  }

  return {ShapeVector{}};
}

TypePtrList BCEWithLogitsLossFuncImpl::InferType(const PrimitivePtr &primitive,
                                                 const ValuePtrList &input_values) const {
  const auto &target_tensor = input_values[kInputIndex1]->cast<tensor::BaseTensorPtr>();
  MS_EXCEPTION_IF_NULL(target_tensor);
  return {target_tensor->Dtype()};
}
REGISTER_SIMPLE_INFER(kNameBCEWithLogitsLoss, BCEWithLogitsLossFuncImpl)
}  // namespace ops
}  // namespace mindspore
