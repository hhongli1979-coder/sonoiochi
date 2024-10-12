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

#include "infer/ops_func_impl/add_ext.h"
#include <memory>
#include "mindspore/ops/ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore::ops {
namespace {
static inline TypePtr PromoteTypeScalar(TypePtr input_type, TypePtr scalar_type) {
  if (input_type->isa<TensorType>()) {
    input_type = input_type->cast<TensorTypePtr>()->element();
  }

  if (scalar_type->isa<TensorType>()) {
    scalar_type = scalar_type->cast<TensorTypePtr>()->element();
  }

  if (IsFloatType(input_type)) {
    return input_type;
  }

  if (input_type->type_id() == kNumberTypeBool) {
    return scalar_type;
  }

  if (IsFloatType(scalar_type)) {
    return scalar_type;
  }

  return input_type;
}
}  // namespace

TypePtr AddExtInferDtype(TypePtr type1, TypePtr type2, const ShapeVector &shape1, const ShapeVector &shape2) {
  if (shape2.size() == 0 && shape1.size() > 0) {
    return PromoteTypeScalar(type1, type2);
  }
  if (shape1.size() == 0 && shape2.size() > 0) {
    return PromoteTypeScalar(type2, type1);
  }

  return PromoteType(type1, type2, "AddExt");
}

TypePtr AddExtFuncImpl::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  auto type1 = input_args[kInputIndex0]->GetType();
  auto type2 = input_args[kInputIndex1]->GetType();
  auto shape1 = input_args[kInputIndex0]->GetShape()->GetShapeVector();
  auto shape2 = input_args[kInputIndex1]->GetShape()->GetShapeVector();

  auto promote_type = AddExtInferDtype(type1, type2, shape1, shape2);
  return {std::make_shared<TensorType>(promote_type)};
}

}  // namespace mindspore::ops
