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
#include <string>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
ShapeFunc ShapeCalc::get_shape_func() const {
  MS_EXCEPTION_IF_NULL(impl_);
  auto shape_func_attr = api::ToRef<mindspore::Primitive>(impl_).GetAttr(kAttrShapeFunc);
  if (shape_func_attr == nullptr) {
    return nullptr;
  }
  auto shape_func = shape_func_attr->cast<ShapeFunctionPtr>();
  MS_EXCEPTION_IF_NULL(shape_func);
  auto func = shape_func->impl();
  return func;
}

MIND_API_OPERATOR_IMPL(ShapeCalc, BaseOperator);
abstract::AbstractBasePtr ShapeCalcInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &prim,
                                         const std::vector<abstract::AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  ShapeArray inputs_shape;
  for (size_t i = 0; i < input_args.size(); ++i) {
    MS_EXCEPTION_IF_NULL(input_args[i]);
    auto input = input_args[i]->cast<abstract::AbstractTensorPtr>();
    if (input == nullptr) {
      MS_EXCEPTION_IF_NULL(input_args[i]->BuildType());
      MS_EXCEPTION(TypeError) << "For '" << prim_name << "', input[" << i << "] must be a Tensor, but got "
                              << input_args[i]->BuildType()->ToString();
    }
    MS_EXCEPTION_IF_NULL(input->shape());
    inputs_shape.push_back(input->shape()->shape());
  }
  std::vector<int64_t> outputs_size;
  if (std::any_of(inputs_shape.begin(), inputs_shape.end(), IsDynamic)) {
    // If any input tensor is dynamic shape, then we can not use the shape func, and attr 'outputs_size' is used to
    // infer the outputs shape
    auto sz = GetValue<std::vector<int64_t>>(prim->GetAttr(kAttrOutputsSize));
    (void)std::copy(sz.begin(), sz.end(), std::back_inserter(outputs_size));
  } else {
    auto shape_func_attr = prim->GetAttr(kAttrShapeFunc);
    MS_EXCEPTION_IF_NULL(shape_func_attr);
    auto shape_func = shape_func_attr->cast<ShapeFunctionPtr>();
    MS_EXCEPTION_IF_NULL(shape_func);
    auto func = shape_func->impl();
    MS_EXCEPTION_IF_NULL(func);
    auto out_shape = func(inputs_shape);
    (void)std::transform(out_shape.begin(), out_shape.end(), std::back_inserter(outputs_size),
                         [](const ShapeVector &sh) { return SizeToLong(sh.size()); });
  }

  if (outputs_size.size() == 1) {
    // single output does not use AbstractTuple to avoid TupleGetItem
    return abstract::MakeAbstract(std::make_shared<abstract::Shape>(ShapeVector{outputs_size[0]}), kInt64);
  }
  // multiple outputs
  std::vector<abstract::BaseShapePtr> outputs_shape;
  for (const auto &s : outputs_size) {
    outputs_shape.push_back(std::make_shared<abstract::Shape>(ShapeVector{s}));
  }
  std::vector<TypePtr> outputs_type(outputs_size.size(), kInt64);
  return abstract::MakeAbstract(std::make_shared<abstract::TupleShape>(outputs_shape),
                                std::make_shared<Tuple>(outputs_type));
}
REGISTER_PRIMITIVE_EVAL_IMPL(ShapeCalc, prim::kPrimShapeCalc, ShapeCalcInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
