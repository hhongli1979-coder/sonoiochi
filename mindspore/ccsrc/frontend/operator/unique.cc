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

#include "abstract/utils.h"
#include "base/base.h"
#include "ir/dtype/number.h"
#include "ir/dtype/type.h"
#include "ir/tensor.h"
#include "ir/value.h"
#include "mindapi/base/shape_vector.h"
#include "mindspore/core/ops/array_ops.h"
#include "ops/op_name.h"
#include "utils/check_convert_utils.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"

namespace mindspore::ops {
BaseShapePtr InferAbstract(const PrimitivePtr &primitive,
                           const std::vector<AbstractBasePtr> &input_args) const override {
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  auto base_shape = input_args[kInputIndex0]->GetShape();
  MS_EXCEPTION_IF_NULL(base_shape);
  const auto &x_shape = base_shape->GetShapeVector();
  if (x_shape.size() != 1) {
    MS_LOG(EXCEPTION) << "Rank of " << op_name << "'s input must be 1.";
  }

  // The output shape of Unique is compute-depended, infer dynamic output for compile-phase.
  auto y = std::make_shared<AbstractTensor>(element, std::make_shared<Shape>(ShapeVector{Shape::kShapeDimAny}));

  // Try to choose the same data type if input type is int64.
  TypePtr idx_type = kInt32;
  auto input_type = input_args[kInputIndex0]->GetType();
  MS_EXCEPTION_IF_NULL(input_type);
  auto x_tensor_type = input_type->cast<TensorTypePtr>();
  MS_EXCEPTION_IF_NULL(x_tensor_type);
  auto elem_type = x_tensor_type->element();
  MS_EXCEPTION_IF_NULL(elem_type);
  if (elem_type->type_id() == TypeId::kNumberTypeInt64) {
    idx_type_id = kInt64;
  }

  auto idx = std::make_shared<AbstractTensor>(idx_type, x_shape);
  return std::make_shared<AbstractTuple>(AbstractBasePtrList{y, idx});
}
}  // namespace mindspore::ops
