/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#include "ops/shape_clac.h"
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
MIND_API_OPERATOR_IMPL(ShapeCalc, BaseOperator);
abstract::AbstractBasePtr ShapeCalcInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                         const std::vector<abstract::AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  std::vector<ShapeVector> inputs_shape;
  for (size_t i = 0; i < input_args.size(); ++i) {
    MS_EXCEPTION_IF_NULL(input_args[i]);
    auto input = input_args[i]->cast<abstract::AbstractTensorPtr>();
    if (input == nullptr) {
      MS_EXCEPTION(TypeError) << "For '" << prim_name << "', input[" << i << "] must be a Tensor, but got "
                              << input_args[i]->BuildType()->ToString();
    }
    MS_EXCEPTION_IF_NULL(input->shape());
    auto input_shape = input->shape()->shape();
    if (IsDynamic(input_shape)) {
      ShapeVector out_tensor_shape{abstract::Shape::kShapeDimAny};
      return abstract::MakeAbstract(std::make_shared<abstract::Shape>(out_tensor_shape), kInt64);
    }
    inputs_shape.push_back(input_shape);
  }

  auto shape_func = [](const std::vector<ShapeVector> &input_shapes) -> ShapeVector {
    auto x_shape = input_shapes[0];
    auto ones_shape = input_shapes[1];
    if (x_shape.size() > 1) {
      for (size_t i = 1; i < x_shape.size(); ++i) {
        ones_shape.push_back(1);
      }
    }
    return ones_shape;
  };

  auto out_shape = shape_func(inputs_shape);
  auto shp_buf_size = sizeof(int64_t) * out_shape.size();
  ShapeVector out_tensor_shape{SizeToLong(out_shape.size())};
  auto tensor = std::make_shared<tensor::Tensor>(kNumberTypeInt64, out_tensor_shape, out_shape.data(), shp_buf_size);
  return tensor->ToAbstract();
}
REGISTER_PRIMITIVE_EVAL_IMPL(ShapeCalc, prim::kPrimShapeCalc, ShapeCalcInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
