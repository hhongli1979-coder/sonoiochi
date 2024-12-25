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
#include <vector>
#include <memory>
#include "infer/ops_func_impl/cell_backward_hook.h"

namespace mindspore {
namespace ops {

BaseShapePtr CellBackwardHookFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                  const std::vector<AbstractBasePtr> &input_args) const {
  abstract::BaseShapePtrList output_list;

  for (const auto &input : input_args) {
    auto input_shape = input->GetShape();
    MS_EXCEPTION_IF_NULL(input_shape);
    (void)output_list.emplace_back(input_shape->Clone());
  }

  return std::make_shared<abstract::TupleShape>(output_list);
}

TypePtr CellBackwardHookFuncImpl::InferType(const PrimitivePtr &primitive,
                                            const std::vector<AbstractBasePtr> &input_args) const {
  TypePtrList output_type_list;

  for (const auto &input : input_args) {
    auto input_type = input->GetType();
    MS_EXCEPTION_IF_NULL(input_type);
    (void)output_type_list.emplace_back(input_type->Clone());
  }

  return std::make_shared<Tuple>(output_type_list);
}

}  // namespace ops
}  // namespace mindspore
