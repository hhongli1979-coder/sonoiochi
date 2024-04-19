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

#include "ops/ops_func_impl/conv_2d_grad.h"

#include <algorithm>
#include <vector>
#include <set>
#include <optional>
#include <string>
#include "abstract/dshape.h"
#include "ops/op_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace ops {
constexpr auto kConv2DGradInputNum = 14;
constexpr auto kDoutShapeSize = 4;

BaseShapePtr GetBiasShape(const std::string &prim_name, const std::vector<AbstractBasePtr> &input_args,
                          const BaseShapePtr &weight_shape_ptr) {
  ShapeVector bias_shape;
  if (!input_args[kInputIndex3]->GetType()->isa<TypeNone>()) {
    auto output_mask_opt = GetArrayValue<int64_t>(input_args[kInputIndex13]);
    if (output_mask_opt.has_value()) {
      const auto &output_mask = output_mask_opt.value();
      const auto kOutputMaskNum = 3;
      (void)CheckAndConvertUtils::CheckInteger("output_mask size", SizeToLong(output_mask.size()), kEqual,
                                               kOutputMaskNum, prim_name);
      if (!output_mask[kIndex2]) {
        // Return bias shape, if bias is no need to grad
        return input_args[kInputIndex3]->GetShape();
      }
    }
    const auto &w_shape = weight_shape_ptr->GetShapeVector();
    if (IsDynamicRank(w_shape)) {
      bias_shape = {abstract::Shape::kShapeRankAny};
    } else {
      if (w_shape.empty()) {
        MS_LOG(EXCEPTION) << "w_shape is empty";
      }
      bias_shape = {w_shape[0]};
    }
  }

  // Bias is none, just return no shape
  return std::make_shared<abstract::Shape>(bias_shape);
}

BaseShapePtr Conv2DGradFuncImpl::InferShape(const PrimitivePtr &primitive,
                                            const std::vector<AbstractBasePtr> &input_args) const {
  auto prim_name = primitive->name();
  CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kConv2DGradInputNum, prim_name);
  auto x_shape_ptr = input_args[kInputIndex1]->GetShape();
  auto weight_shape_ptr = input_args[kInputIndex2]->GetShape();
  auto bias_shape_ptr = GetBiasShape(prim_name, input_args, weight_shape_ptr);

  return std::make_shared<abstract::TupleShape>(
    std::vector<abstract::BaseShapePtr>{x_shape_ptr, weight_shape_ptr, bias_shape_ptr});
}

TypePtr Conv2DGradFuncImpl::InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) const {
  auto x_type_ptr = input_args[kInputIndex1]->GetType();
  auto weight_type_ptr = input_args[kInputIndex2]->GetType();
  return std::make_shared<Tuple>(std::vector<TypePtr>{x_type_ptr, weight_type_ptr, x_type_ptr});
}
}  // namespace ops
}  // namespace mindspore
