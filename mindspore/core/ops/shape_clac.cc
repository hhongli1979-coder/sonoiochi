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
void ShapeCalc::set_source(const std::string &source) { (void)this->AddAttr(kAttrSource, api::MakeValue(source)); }
std::string ShapeCalc::get_source() const { return GetValue<std::string>(GetAttr(kAttrSource)); }

MIND_API_OPERATOR_IMPL(ShapeCalc, BaseOperator);
abstract::AbstractBasePtr ShapeCalcInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &prim,
                                         const std::vector<abstract::AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  bool all_input_static_shape = true;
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
      all_input_static_shape = false;
    }
    inputs_shape.push_back(input_shape);
  }
  std::vector<int64_t> outputs_size_list;
  if (!all_input_static_shape) {
    // If any input tensor is dynamic shape, then we can not use the shape func, and attr 'outputs_size' is used to
    // infer the outputs shape
    auto outputs_size = GetValue<std::vector<int64_t>>(prim->GetAttr(kAttrOutputsSize));
    (void)std::copy(outputs_size.begin(), outputs_size.end(), std::back_inserter(outputs_size_list));
  } else {
    auto source = GetValue<std::string>(prim->GetAttr(kAttrSource));
    auto shape_func = ShapeFunctionRegister::Instance().GetShapeFunc(source);
    MS_EXCEPTION_IF_NULL(shape_func);
    auto out_shape = shape_func(inputs_shape);
    (void)std::transform(out_shape.begin(), out_shape.end(), std::back_inserter(outputs_size_list),
                         [](const ShapeVector &sh) { return SizeToLong(sh.size()); });
  }

  if (outputs_size_list.size() == 1) {
    // single output does not use AbstractTuple to avoid TupleGetItem
    return abstract::MakeAbstract(std::make_shared<abstract::Shape>({outputs_size_list[0]}), kInt64);
  }
  // multiple outputs
  std::vector<abstract::BaseShapePtr> outputs_shape;
  for (const auto &sz : outputs_size_list) {
    outputs_shape.push_back(std::make_shared<abstract::Shape>({sz}));
  }
  std::vector<TypePtr> outputs_type(outputs_size_list.size(), kInt64);
  return abstract::MakeAbstract(std::make_shared<abstract::TupleShape>(outputs_shape),
                                std::make_shared<Tuple>(outputs_type));
}
REGISTER_PRIMITIVE_EVAL_IMPL(ShapeCalc, prim::kPrimShapeCalc, ShapeCalcInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
