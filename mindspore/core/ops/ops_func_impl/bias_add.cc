/**
 * Copyright 2020-2023 Huawei Technologies Co., Ltd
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

#include "ops/ops_func_impl/bias_add.h"

#include <unordered_map>
#include <utility>
#include <memory>
#include <string>
#include <vector>

#include "mindapi/src/helper.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace ops {
BaseShapePtr BiasAddFuncImpl::InferShape(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) const {
  auto input_shape_base = input_args[kInputIndex0]->GetShape();
  auto bias_shape_base = input_args[kInputIndex1]->GetShape();
  const auto &input_shape = input_shape_base->GetShapeVector();
  const auto &bias_shape = bias_shape_base->GetShapeVector();
  if (IsDynamicRank(input_shape)) {
    return std::make_shared<abstract::TensorShape>(ShapeVector{abstract::Shape::kShapeRankAny});
  }
  auto data_format_ptr = input_args[kInputIndex2]->GetValue();
  MS_EXCEPTION_IF_NULL(data_format_ptr);
  auto data_format_opt = GetScalarValue<std::string>(data_format_ptr);
  auto data_format = data_format_opt.value();
  if (!data_format_opt.has_value()) {
    return input_shape_base->Clone();
  }
  // infer channel dim by bias dim
  ShapeVector output_shape(input_shape);
  if (!IsDynamic(bias_shape)) {
    if ((data_format == kFormatNCHW || data_format == "NCDHW") && input_shape[1] == abstract::Shape::kShapeDimAny) {
      output_shape[1] = bias_shape[0];
    }
    if (data_format == kFormatNCHW && input_shape.back() == abstract::Shape::kShapeDimAny) {
      output_shape.back() = bias_shape[0];
    }
  }
  return std::make_shared<abstract::TensorShape>(std::move(output_shape));
}
TypePtr BiasAddFuncImpl::InferType(const PrimitivePtr &primitive,
                                   const std::vector<AbstractBasePtr> &input_args) const {
  auto input_type = input_args[0]->GetType();
  return input_type->Clone();
}
}  // namespace ops
}  // namespace mindspore
