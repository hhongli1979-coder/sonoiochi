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

#include "ops/ops_func_impl/rotary_mul.h"
#include <string>
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr RotaryMulFuncImpl::InferShape(const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) const {
  return input_args[kIndex0]->GetShape()->Clone();
}

TypePtr RotaryMulFuncImpl::InferType(const PrimitivePtr &primitive,
                                     const std::vector<AbstractBasePtr> &input_args) const {
  return input_args[kIndex0]->GetType();
}

int32_t RotaryMulFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) const {
  const auto &x_shape = input_args[kIndex0]->GetShape()->GetShapeVector();
  const auto &r1_shape = input_args[kIndex1]->GetShape()->GetShapeVector();
  const auto &r2_shape = input_args[kIndex2]->GetShape()->GetShapeVector();

  if (MS_UNLIKELY(IsDynamic(x_shape) || IsDynamic(r1_shape) || IsDynamic(r2_shape))) {
    return OP_CHECK_RETRY;
  }

  constexpr size_t kRank = 4;
  MS_CHECK_VALUE(x_shape.size() == kRank && r1_shape.size() == kRank && r2_shape.size() == kRank,
                 "For RotaryMul, the rank of x, r1 and r2 must be 4, but get rank " + std::to_string(x_shape.size()) +
                   ", " + std::to_string(r1_shape.size()) + ", " + std::to_string(r2_shape.size()) + ".");

  return OP_CHECK_SUCCESS;
}
}  // namespace ops
}  // namespace mindspore
