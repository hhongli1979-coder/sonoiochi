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

#include "ops/ops_func_impl/unique.h"

#include <vector>
#include <memory>
#include "ops/op_name.h"
#include "utils/convert_utils_base.h"
#include "utils/shape_utils.h"
#include "utils/log_adapter.h"
#include "ir/primitive.h"
#include "abstract/dshape.h"
#include "base/base.h"

namespace mindspore::ops {
BaseShapePtr UnqiueFuncImpl::InferShape(const PrimitivePtr &, const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  auto base_shape = input_args[kInputIndex0]->GetShape();
  MS_EXCEPTION_IF_NULL(base_shape);
  const auto &shape = base_shape->GetShapeVector();
  if (shape.size() != 1) {
    MS_LOG(EXCEPTION) << "For Primitive[Unique], rank of input must be 1.";
  }

  // Shape of y is the same as input for maximum memory allocation.
  BaseShapePtrList shape_list = {std::make_shared<abstract::Shape>(shape), std::make_shared<abstract::Shape>(shape)};
  return std::make_shared<abstract::TupleShape>(shape_list);
}

TypePtr UnqiueFuncImpl::InferType(const PrimitivePtr &, const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  auto input_type = input_args[kInputIndex0]->GetType();
  MS_EXCEPTION_IF_NULL(input_type);

  // Try to choose the same data type if input type is int64.
  auto idx_type_id = kInt32;
  auto x_tensor_type = input_type->cast<TensorTypePtr>();
  MS_EXCEPTION_IF_NULL(x_tensor_type);
  auto elem_type = x_tensor_type->element();
  MS_EXCEPTION_IF_NULL(elem_type);
  if (elem_type->type_id() == TypeId::kNumberTypeInt64) {
    idx_type_id = kInt64;
  }
  auto idx_type = std::make_shared<TensorType>(idx_type_id);
  return std::make_shared<Tuple>(std::vector<TypePtr>{input_type, idx_type});
}
}  // namespace mindspore::ops
