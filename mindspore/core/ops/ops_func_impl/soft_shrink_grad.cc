/**
 * Copyright 2021-2023 Huawei Technologies Co., Ltd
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

#include "ops/ops_func_impl/soft_shrink_grad.h"
#include <memory>
#include "abstract/dshape.h"
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr SoftShrinkGradFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                const std::vector<AbstractBasePtr> &input_args) const {
  const auto &input_grad_shape = input_args[kInputIndex0]->GetShape()->GetShapeVector();
  const auto &input_x_shape = input_args[kInputIndex1]->GetShape()->GetShapeVector();
  if (MS_LIKELY(!(IsDynamic(input_x_shape) || IsDynamic(input_grad_shape)))) {
    MS_CHECK_VALUE(
      input_x_shape == input_grad_shape,
      CheckAndConvertUtils::FormatCheckMsg("input_shape", input_grad_shape, kEqual, input_x_shape, primitive));
  }
  return std::make_shared<abstract::TensorShape>(input_x_shape);
}

TypePtr SoftShrinkGradFuncImpl::InferType(const PrimitivePtr &primitive,
                                          const std::vector<AbstractBasePtr> &input_args) const {
  auto x_type = input_args[1]->GetType()->Clone();
  return x_type;
}

int32_t SoftShrinkGradFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                                const std::vector<AbstractBasePtr> &input_args) const {
  auto lambd_opt = GetScalarValue<double>(input_args[2]->GetValue());
  if (MS_UNLIKELY(!lambd_opt.has_value())) {
    return OP_CHECK_RETRY;
  }
  auto lambd = lambd_opt.value();
  if (MS_UNLIKELY(lambd < 0)) {
    MS_LOG(EXCEPTION) << "For " << primitive->name() << ", `lambd` should be greater than or equal to 0, but got "
                      << lambd << ".";
  }
  return OP_CHECK_SUCCESS;
}
}  // namespace ops
}  // namespace mindspore
