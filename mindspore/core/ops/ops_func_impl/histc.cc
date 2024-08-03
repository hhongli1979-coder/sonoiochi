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

#include "ops/ops_func_impl/histc.h"
#include <algorithm>
#include <memory>
#include <utility>
#include <set>
#include "abstract/dshape.h"
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/shape_utils.h"
#include "ops/ops_func_impl/simple_infer.h"

namespace mindspore {
namespace ops {
BaseShapePtr HistcFuncImpl::InferShape(const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto bins_value = input_args[kInputIndex1]->GetValue();
  auto min_value = input_args[kInputIndex2]->GetValue();
  auto max_value = input_args[kInputIndex3]->GetValue();
  MS_EXCEPTION_IF_NULL(bins_value);
  MS_EXCEPTION_IF_NULL(min_value);
  MS_EXCEPTION_IF_NULL(max_value);
  auto bins_ptr = GetScalarValue<int64_t>(bins_value);
  auto min_ptr = GetScalarValue<float>(min_value);
  auto max_ptr = GetScalarValue<float>(max_value);
  auto bins_val = bins_ptr.has_value() ? bins_ptr.value() : 0;
  auto min_val = min_ptr.has_value() ? min_ptr.value() : 0;
  auto max_val = max_ptr.has_value() ? max_ptr.value() : 0;
  if (bins_val <= 0) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', attr 'bins' value should greater than 0. but get "
                             << bins_val << ". ";
  }
  if (min_val > max_val) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << "',  attr 'min' value should not greater than attr 'max'. "
                             << "but get attr min = " << min_val << ", attr max = " << max_val << ". ";
  }
  return std::make_shared<abstract::Shape>(ShapeVector{bins_val});
}

TypePtr HistcFuncImpl::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32, kInt32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("input", input_args[kInputIndex0]->GetType(), valid_types,
                                                   primitive->name());
  auto bins_type = input_args[kInputIndex1]->GetType();
  auto min_type = input_args[kInputIndex2]->GetType();
  auto max_type = input_args[kInputIndex3]->GetType();
  const std::set<TypePtr> bins_attr_types = {kInt8, kInt16, kInt32, kInt64};
  const std::set<TypePtr> m_attr_types = {kInt8, kInt16, kInt32, kInt64, kFloat16, kFloat32};
  CheckAndConvertUtils::CheckTypeValid("bins", bins_type, bins_attr_types, primitive->name());
  CheckAndConvertUtils::CheckTypeValid("min", min_type, m_attr_types, primitive->name());
  CheckAndConvertUtils::CheckTypeValid("max", max_type, m_attr_types, primitive->name());
  return std::make_shared<TensorType>(kInt32);
}
}  // namespace ops
}  // namespace mindspore
