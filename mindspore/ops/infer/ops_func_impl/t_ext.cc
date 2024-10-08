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

#include "infer/ops_func_impl/t_ext.h"
#include <vector>
#include <map>
#include <string>
#include "mindspore/ops/ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"
#include "mindspore/ops/op_def/op_name.h"
#include "utils/convert_utils_base.h"
#include "ops/ops_func_impl/simple_infer.h"

namespace mindspore::ops {
BaseShapePtr TExtFuncImpl::InferShape(const PrimitivePtr &primitive,
                                      const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kIndex0]);
  auto x_shape = input_args[kInputIndex0]->GetShape()->GetShapeVector();
  ShapeVector out_shape;
  // support dynamic rank
  if (IsDynamicRank(x_shape)) {
    return std::make_shared<abstract::Shape>(ShapeVector({abstract::Shape::kShapeRankAny}));
  }
  // support dynamic shape
  if (IsDynamic(x_shape)) {
    ShapeVector shape_out;
    for (size_t i = 0; i < x_shape.size(); ++i) {
      shape_out.push_back(abstract::Shape::kShapeDimAny);
    }
    return std::make_shared<abstract::Shape>(shape_out);
  }
  auto x_rank = x_shape.size();
  out_shape.resize(x_rank);
  std::reverse_copy(x_shape.begin(), x_shape.end(), out_shape.begin());
  return std::make_shared<abstract::TensorShape>(out_shape);
}

TypePtr TExtFuncImpl::InferType(const PrimitivePtr &primitive,
                                const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kIndex0]);
  auto input_type = input_args[kIndex0]->GetType();
  return input_type->Clone();
}

int32_t TExtFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                      const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  auto dims = input_args[kIndex0]->GetShape()->GetShapeVector().size();
  MS_CHECK_VALUE(dims >= 0 && dims <=2,
                  "For 't', the input dims must be in range [0, 2], but got " + std::to_string(dims));
  return OP_CHECK_SUCCESS;
}

ShapeArray TExtFuncImpl::InferShape(const PrimitivePtr &primitive, const ValuePtrList &input_values) const {
  MS_EXCEPTION_IF_NULL(input_values[kIndex0]);
  const auto &x_tensor = input_values[kIndex0]->cast<tensor::BaseTensorPtr>();
  auto x_shape = x_tensor->shape();
  // support dynamic rank
  if (IsDynamicRank(x_shape)) {
    return {ShapeVector({abstract::Shape::kShapeRankAny})};
  }
  // support dynamic shape
  if (IsDynamic(x_shape)) {
    ShapeVector shape_out;
    for (size_t i = 0; i < x_shape.size(); ++i) {
      shape_out.push_back(abstract::Shape::kShapeDimAny);
    }
    return {shape_out};
  }
  auto x_rank = x_shape.size();
  MS_CHECK_VALUE(x_rank >= 0 && x_rank <=2,
                  "For 't', the input dims must be in range [0, 2], but got " + std::to_string(x_rank));
  ShapeVector out_shape;
  out_shape.resize(x_rank);
  std::reverse_copy(x_shape.begin(), x_shape.end(), out_shape.begin());
  return {out_shape};
}

TypePtrList TExtFuncImpl::InferType(const PrimitivePtr &primitive, const ValuePtrList &input_values) const {
  const auto &x_tensor = input_values[kIndex0]->cast<tensor::BaseTensorPtr>();
  MS_EXCEPTION_IF_NULL(x_tensor);
  const auto &input_type = x_tensor->Dtype();
  return {input_type};
}

REGISTER_SIMPLE_INFER(kNameTExt, TExtFuncImpl)
}  // namespace mindspore::ops
