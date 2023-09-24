/**
 * Copyright 2022-2023 Huawei Technologies Co., Ltd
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

#include "ops/ops_func_impl/bernoulli.h"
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
BaseShapePtr BernoulliFuncImpl::InferShape(const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) const {
  const auto &x_shape = input_args[0]->GetShape()->GetShapeVector();
  const auto &p_shape = input_args[1]->GetShape()->GetShapeVector();
  if (MS_LIKELY(!IsDynamic(x_shape) && !IsDynamic(p_shape))) {
    if (SizeOf(p_shape) != 1 && p_shape != x_shape) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', "
                               << "'x' and 'p' should have same shape or 'p' have a size of 1.";
    }
  }
  return std::make_shared<abstract::TensorShape>(x_shape);
}

TypePtr BernoulliFuncImpl::InferType(const PrimitivePtr &primitive,
                                     const std::vector<AbstractBasePtr> &input_args) const {
  auto x_type = input_args.at(0)->GetType();
  return x_type->Clone();
}

int32_t BernoulliFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) const {
  auto seed_opt = GetScalarValue<int64_t>(input_args[2]->GetValue());
  if (MS_UNLIKELY(!seed_opt.has_value())) {
    return OP_CHECK_RETRY;
  }
  auto seed = seed_opt.value();
  if (MS_UNLIKELY(seed < 0 && seed != -1)) {
    MS_LOG(EXCEPTION) << "For " << primitive->name() << ", `seed` must be -1 or a non-negative integer, but got "
                      << seed << ".";
  }
  return OP_CHECK_SUCCESS;
}
}  // namespace ops
}  // namespace mindspore
