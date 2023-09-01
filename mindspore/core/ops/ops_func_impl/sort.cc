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
#include "ops/ops_func_impl/sort.h"
#include <memory>
#include <utility>
#include "abstract/dshape.h"
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr SortFuncImpl::InferShape(const PrimitivePtr &primitive,
                                      const std::vector<AbstractBasePtr> &input_args) const {
  auto x_shape = input_args[0]->GetShape();
  return std::make_shared<abstract::TupleShape>(
    std::move(std::vector<abstract::BaseShapePtr>{x_shape->Clone(), x_shape->Clone()}));
}

TypePtr SortFuncImpl::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  auto x_type = input_args[0]->GetType()->Clone();
  std::vector<TypePtr> types;
  types.push_back(std::move(x_type));
  types.push_back(std::move(std::make_shared<TensorType>(kInt32)));
  return std::make_shared<Tuple>(std::move(types));
}

int32_t SortFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                      const std::vector<AbstractBasePtr> &input_args) const {
  auto x_shape = input_args[0]->GetShape()->GetShapeVector();
  auto axis_opt = GetScalarValue<int64_t>(input_args[kInputIndex1]->GetValue());
  if (MS_UNLIKELY(IsDynamicRank(x_shape) || (!axis_opt.has_value()))) {
    return OP_CHECK_RETRY;
  }
  auto x_rank = SizeToLong(x_shape.size());
  auto axis = axis_opt.value();
  MS_CHECK_VALUE(-x_rank <= axis && axis < x_rank, CheckAndConvertUtils::FormatCheckInRangeMsg<int64_t>(
                                                     "axis", axis, kIncludeLeft, {-x_rank, x_rank}, primitive));
  return OP_CHECK_SUCCESS;
}
}  // namespace ops
}  // namespace mindspore
