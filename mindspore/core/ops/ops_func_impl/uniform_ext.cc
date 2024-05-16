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
#include "ops/ops_func_impl/uniform_ext.h"
#include <utility>
#include <memory>
#include "ops/op_utils.h"
#include "ir/dtype.h"
#include "ops/op_name.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr UniformExtFuncImpl::InferShape(const PrimitivePtr &primitive,
                                            const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);

  auto from_value = input_args[kInputIndex1]->GetValue();
  auto from_value_dtype = input_args[kInputIndex1]->GetType();
  std::optional<double> from_value_scalar = std::nullopt;

  if (from_value_dtype == kFloat32) {
    from_value_scalar = GetScalarValue<float>(from_value);
  } else if (from_value_dtype == kFloat64) {
    from_value_scalar = GetScalarValue<double>(from_value);
  } else if (from_value_dtype == kInt64) {
    from_value_scalar = GetScalarValue<int64_t>(from_value);
  } else if (from_value_dtype == kBool) {
    from_value_scalar = GetScalarValue<bool>(from_value);
  }

  auto to_value = input_args[kInputIndex2]->GetValue();
  auto to_value_dtype = input_args[kInputIndex2]->GetType();
  std::optional<double> to_value_scalar = std::nullopt;

  if (to_value_dtype == kFloat32) {
    to_value_scalar = GetScalarValue<float>(to_value);
  } else if (to_value_dtype == kFloat64) {
    to_value_scalar = GetScalarValue<double>(to_value);
  } else if (to_value_dtype == kInt64) {
    to_value_scalar = GetScalarValue<int64_t>(to_value);
  } else if (to_value_dtype == kBool) {
    to_value_scalar = GetScalarValue<bool>(to_value);
  }

  if (from_value_scalar.has_value() && to_value_scalar.has_value()) {
    auto from = from_value_scalar.value();
    auto to = to_value_scalar.value();
    if (from > to) {
      MS_EXCEPTION(RuntimeError) << "For 'UniformExt', 'from_' should be less than or equal to 'to', but got 'from_': "
                                 << from << ", 'to': " << to << ".";
    }
  }

  return input_args[0]->GetShape();
}

TypePtr UniformExtFuncImpl::InferType(const PrimitivePtr &primitive,
                                      const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  MS_EXCEPTION_IF_NULL(input_args[0]);
  auto x_type = input_args[0]->GetType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_type, common_valid_types_with_complex_and_bool, prim_name);
  return x_type;
}
}  // namespace ops
}  // namespace mindspore
