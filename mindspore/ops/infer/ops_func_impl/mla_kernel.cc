/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "infer/ops_func_impl/mla_kernel.h"
#include <set>
#include <string>
#include <utility>
#include "abstract/ops/primitive_infer_map.h"
#include "mindspore/ops/op_def/nn_ops.h"
#include "utils/check_convert_utils.h"
#include "ops/primitive_c.h"
#include "mindapi/helper.h"
#include "include/api/data_type.h"

namespace mindspore {
namespace ops {
BaseShapePtr MlaKernelFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                 const std::vector<AbstractBasePtr> &input_args) const {
  constexpr size_t DIM_0 = 0;
  constexpr size_t DIM_1 = 1;
  constexpr size_t DIM_2 = 2;
  constexpr size_t DIM_3 = 3;
  auto query_shape_ptr = input_args[kMlaKernelInputQueryIndex]->GetShape();
  auto query_shape = query_shape_ptr->GetShapeVector();
  auto attention_out_shape = query_shape;
  ShapeVector lse_out_shape;
  auto is_ring_value = input_args[kMlaKernelInputIsRingIndex]->GetValue();
  auto is_ring = GetScalarValue<int64_t>(is_ring_value).value();
  if (is_ring != 0) {
    lse_out_shape = query_shape;
    if (query_shape.size() == DIM_2) {
      lse_out_shape[DIM_1] = 1;
    } else if (query_shape.size() == DIM_3) {
      lse_out_shape[DIM_2] = 1;
    } else {
      lse_out_shape[DIM_0] = 0;
    }
  } else {
    lse_out_shape.push_back(0);
  }
  return std::make_shared<abstract::TupleShape>(abstract::BaseShapePtrList({attention_out_shape, lse_out_shape}));
}

TypePtr MlaKernelFuncImpl::InferType(const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) const {
  auto query_type = input_args[kMlaKernelInputQueryIndex]->GetType();
  auto q_rope_type = input_args[kMlaKernelInputQropeIndex]->GetType();
  std::vector<TypePtr> types_list = {q_rope_type, query_type};
  return std::make_shared<Tuple>(types_list);
}
}  // namespace ops
}  // namespace mindspore
