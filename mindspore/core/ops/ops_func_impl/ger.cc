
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

#include "ops/ops_func_impl/ger.h"

#include <algorithm>
#include "abstract/dshape.h"
#include "ops/op_name.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr GerFuncImpl::InferShape(const PrimitivePtr &primitive,
                                     const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  // Get input tensor shape.
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  auto first_base_shape = input_args[kInputIndex0]->GetShape();
  MS_EXCEPTION_IF_NULL(first_base_shape);
  const auto &first_input_shape = first_base_shape->GetShapeVector();

  MS_EXCEPTION_IF_NULL(input_args[kInputIndex1]);
  auto second_base_shape = input_args[kInputIndex1]->GetShape();
  MS_EXCEPTION_IF_NULL(second_base_shape);
  const auto &second_input_shape = second_base_shape->GetShapeVector();
  // dynamic rank.
  if (IsDynamicRank(first_input_shape) || IsDynamicRank(second_input_shape)) {
    ShapeVector dyn_out{abstract::TensorShape::kShapeDimAny, abstract::TensorShape::kShapeDimAny};
    return std::make_shared<abstract::TensorShape>(dyn_out);
  }

  int64_t batch_rank = 0;
  if (primitive->HasAttr(kBatchRank)) {
    auto value_ptr = primitive->GetAttr(kBatchRank);
    batch_rank = GetValue<int64_t>(value_ptr);
  }

  std::vector<int64_t> out_shape;
  if (batch_rank == 0) {
    out_shape = {first_input_shape[0], second_input_shape[0]};
  } else {
    out_shape.resize(first_input_shape.size() + 1, 1);
    size_t shape_index = 0;
    for (; shape_index < first_input_shape.size() - 1; shape_index++) {
      out_shape[shape_index] = first_input_shape[shape_index];
    }
    out_shape[shape_index] = first_input_shape[first_input_shape.size() - 1];
    out_shape[shape_index + 1] = second_input_shape[second_input_shape.size() - 1];
  }
  return std::make_shared<abstract::TensorShape>(out_shape);
}

TypePtr GerFuncImpl::InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  auto x_type = input_args[kInputIndex0]->GetType();
  MS_EXCEPTION_IF_NULL(x_type);
  return x_type;
}

}  // namespace ops
}  // namespace mindspore
