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
#include <vector>
#include <set>
#include <memory>
#include "ops/ops_func_impl/polygamma.h"
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace ops {
int32_t PolygammaFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) const {
  // check the first parameter: n's value, it should be greater than or equal to 1.
  auto n_ptr = input_args[kInputIndex0]->GetValue();
  auto n_opt = GetScalarValue<int64_t>(n_ptr);
  if (!n_opt.has_value()) {
    MS_LOG(EXCEPTION) << "For " << primitive->name()
                      << ", The value of n is invalid, should provide a tensor which has a single int value!";
  }
  auto n_value = n_opt.value();
  MS_CHECK_VALUE(n_value >= 1,
                 CheckAndConvertUtils::FormatCheckIntegerMsg("derivative order", n_value, kGreaterEqual, 1, primitive));
  return OP_CHECK_SUCCESS;
}

BaseShapePtr PolygammaFuncImpl::InferShape(const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) const {
  // output tensor should have the same shape as the second (index: 1) argument: input.
  auto x_shape_ptr = input_args[kInputIndex1]->GetShape();
  const auto &x_shape = x_shape_ptr->GetShapeVector();
  return std::make_shared<abstract::Shape>(x_shape);
}

TypePtr PolygammaFuncImpl::InferType(const PrimitivePtr &primitive,
                                     const std::vector<AbstractBasePtr> &input_args) const {
  auto prim_name = primitive->name();
  auto n_type = input_args[kInputIndex0]->GetType();
  auto x_type = input_args[kInputIndex1]->GetType();
  const std::set<TypePtr> n_valid_types = {kInt32, kInt64};
  const std::set<TypePtr> x_valid_types = {kFloat16, kFloat32, kFloat64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("n", n_type, n_valid_types, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("input", x_type, x_valid_types, prim_name);
  return x_type;
}
}  // namespace ops
}  // namespace mindspore
