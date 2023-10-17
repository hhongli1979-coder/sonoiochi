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

#include "ops/ops_func_impl/list_equal.h"
#include "utils/check_convert_utils.h"
#include "ops/op_utils.h"
#include "ops/ops_frontend_func_impl.h"

namespace mindspore {
namespace ops {
BaseShapePtr ListEqualFuncImpl::InferShape(const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) const {
  return abstract::kNoShape;
}

TypePtr ListEqualFuncImpl::InferType(const PrimitivePtr &primitive,
                                     const std::vector<AbstractBasePtr> &input_args) const {
  // Valid types: kBool.
  return kBool;
}

class ListEqualFrontendFuncImpl : public OpFrontendFuncImpl {
 public:
  // Do not override this interface if the op has no InferValue
  ValuePtr InferValue(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    constexpr size_t x_index = 0;
    constexpr size_t y_index = 1;
    auto x_abs = input_args[x_index];
    auto y_abs = input_args[y_index];
    auto seqx_abs = x_abs->cast<abstract::AbstractSequencePtr>();
    auto seqy_abs = y_abs->cast<abstract::AbstractSequencePtr>();
    if (seqx_abs->dynamic_len() || seqy_abs->dynamic_len() || seqx_abs->GetValue() == kValueAny ||
        seqy_abs->GetValue() == kValueAny) {
      return kValueAny;
    }
    return MakeValue(*seqx_abs->GetValue() == *seqy_abs->GetValue());
  }
};

REGISTER_PRIMITIVE_FUNCTION_FRONTEND_FUNC_IMPL("ListEqual", ListEqualFrontendFuncImpl);
}  // namespace ops
}  // namespace mindspore
