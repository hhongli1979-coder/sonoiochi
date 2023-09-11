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

#include "ops/ops_func_impl/standard_normal.h"

#include <algorithm>

#include "abstract/dshape.h"
#include "mindapi/ir/value.h"
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr StandardNormalFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                const std::vector<AbstractBasePtr> &input_args) const {
  return GetTensorShapeValue(primitive, input_args.at(kInputIndex0)->GetValue());
}

TypePtr StandardNormalFuncImpl::InferType(const PrimitivePtr &primitive,
                                          const std::vector<AbstractBasePtr> &input_args) const {
  return std::make_shared<TensorType>(kFloat32);
}

int32_t StandardNormalFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                                const std::vector<AbstractBasePtr> &input_args) const {
  auto seed_opt = GetScalarValue<int64_t>(input_args[1]->GetValue());
  if (MS_UNLIKELY(!seed_opt.has_value())) {
    return OP_CHECK_RETRY;
  }
  auto seed = seed_opt.value();
  if (MS_UNLIKELY(seed < 0)) {
    MS_LOG(EXCEPTION) << "For " << primitive->name() << ", `seed` must be a non-negative integer, but got " << seed
                      << ".";
  }
  auto seed1_opt = GetScalarValue<int64_t>(input_args[2]->GetValue());
  if (MS_UNLIKELY(!seed1_opt.has_value())) {
    return OP_CHECK_RETRY;
  }
  auto seed1 = seed1_opt.value();
  if (MS_UNLIKELY(seed1 < 0)) {
    MS_LOG(EXCEPTION) << "For " << primitive->name() << ", `seed1` must be a non-negative integer, but got " << seed1
                      << ".";
  }
  return OP_CHECK_SUCCESS;
}

}  // namespace ops
}  // namespace mindspore
